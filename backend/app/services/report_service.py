import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import (
    AdaptationEvent,
    Dataset,
    DriftEvent,
    Experiment,
    ExperimentResult,
    ModelVersion,
    Prediction,
    ReportRecord,
    Transaction,
)


def _create_confusion_chart(cm: Dict[str, int], out_path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=150)
    mat = [[cm.get("tn", 0), cm.get("fp", 0)], [cm.get("fn", 0), cm.get("tp", 0)]]
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred Legit", "Pred Fraud"])
    ax.set_yticklabels(["Actual Legit", "Actual Fraud"])
    ax.set_title("Confusion Matrix", fontsize=11, fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i][j]), ha="center", va="center", color="black", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _create_comparison_chart(rows: List[Dict[str, Any]], out_path: Path) -> Optional[Path]:
    if not rows:
        return None
    names = [r["name"][:22] for r in rows[:6]]
    pr_aucs = [r["pr_auc"] for r in rows[:6]]
    f1s = [r["f1_score"] for r in rows[:6]]

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
    x = range(len(names))
    w = 0.35
    ax.bar([i - w / 2 for i in x], pr_aucs, width=w, label="PR-AUC", color="#0284c7")
    ax.bar([i + w / 2 for i in x], f1s, width=w, label="F1-Score", color="#0f172a")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Experimental Model Performance Comparison", fontsize=11, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_research_pdf_report(
    db: Session,
    title: Optional[str] = None,
    experiment_id: Optional[int] = None,
) -> ReportRecord:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pdf_path = settings.REPORTS_DIR / f"research_report_{ts}.pdf"

    dataset = db.query(Dataset).filter(Dataset.is_active == True).first() or db.query(Dataset).order_by(Dataset.id.desc()).first()  # noqa: E712
    exp_q = db.query(Experiment).order_by(Experiment.id.desc())
    experiments = [exp_q.filter(Experiment.id == experiment_id).first()] if experiment_id else exp_q.limit(6).all()
    experiments = [e for e in experiments if e is not None]
    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active == True).order_by(ModelVersion.id.desc()).first()  # noqa: E712
    drift_events = db.query(DriftEvent).order_by(DriftEvent.id.desc()).limit(10).all()
    adapt_events = db.query(AdaptationEvent).order_by(AdaptationEvent.id.desc()).limit(10).all()

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], textColor=colors.HexColor("#0F172A"), spaceAfter=10)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], textColor=colors.HexColor("#0284C7"), spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13.5, spaceAfter=6)

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=0.65 * inch, rightMargin=0.65 * inch)
    story: List[Any] = []

    report_title = title or "An Adaptive and Explainable Temporal-Contextual Framework for Credit Card Fraud Detection Under Concept Drift"
    story.append(Paragraph(report_title, h1))
    story.append(Paragraph(f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}", body))
    story.append(Spacer(1, 8))

    # 1-3. Dataset Info & Statistics
    story.append(Paragraph("1. Dataset Information & Statistical Summary", h2))
    if dataset:
        story.append(
            Paragraph(
                f"Active Dataset: <b>{dataset.name}</b> ({dataset.filename}) | Rows: {dataset.row_count:,} | "
                f"Features: {dataset.column_count} | Fraud Cases: {dataset.fraud_count:,} ({dataset.fraud_percentage:.4f}%) | "
                f"Legitimate Cases: {dataset.legit_count:,} | Missing Values: {dataset.missing_values_count} | "
                f"Duplicates: {dataset.duplicate_rows_count}.",
                body,
            )
        )
        story.append(
            Paragraph(
                "Dataset Identity Constraint: Anonymized PCA features (V1–V28) do not contain customer identifiers; "
                "all temporal-contextual baselines are computed strictly from causal historical transaction streams.",
                body,
            )
        )
    else:
        story.append(Paragraph("No dataset uploaded yet.", body))

    # 4-5. Preprocessing & Temporal-Contextual Features
    story.append(Paragraph("2. Preprocessing & Temporal-Contextual Feature Engineering", h2))
    story.append(
        Paragraph(
            "Transactions are sorted strictly chronologically by Time and split 70% Train / 15% Validation / 15% Test without random shuffling. "
            "Scalers (RobustScaler) and class imbalance samplers are fitted exclusively on the training partition. "
            "Causal temporal-contextual features include time differences, cyclic 24-hour encodings, shifted rolling amount means/std, "
            "amount anomaly z-scores, sliding time-window transaction counts/frequencies, and PCA L2-norm deviations.",
            body,
        )
    )

    # 6-9. Model Configuration, Imbalance, Drift & Adaptive Learning
    story.append(Paragraph("3. Model Configuration, Imbalance, Drift & Adaptation", h2))
    if active_mv:
        m = active_mv.metrics or {}
        story.append(
            Paragraph(
                f"Active Model Version: <b>{active_mv.version_tag}</b> | Feature Mode: {active_mv.feature_mode} | "
                f"Imbalance Strategy: {active_mv.imbalance_strategy} | Training Time: {active_mv.training_time_sec}s | "
                f"Avg Inference Latency: {active_mv.avg_inference_latency_ms} ms | PR-AUC: {m.get('pr_auc', 0):.4f} | "
                f"Precision: {m.get('precision', 0):.4f} | Recall: {m.get('recall', 0):.4f} | FPR: {m.get('fpr', 0):.4f}.",
                body,
            )
        )
    story.append(
        Paragraph(
            f"Concept Drift Monitoring tracks ADWIN, DDM, and EDDM error-rate streams (updated only when ground-truth labels arrive) "
            f"alongside unsupervised KS/PSI feature distribution drift. Recorded Drift Events: {len(drift_events)}. "
            f"Recorded Adaptive Updates: {len(adapt_events)}.",
            body,
        )
    )

    # 10-13. Performance Evaluation & Charts
    story.append(Paragraph("4. Experimental Evaluation & Ablation Results", h2))
    comp_rows = []
    table_data = [["Experiment", "Algorithm", "Features", "Imbalance", "Precision", "Recall", "F1", "PR-AUC", "MCC", "FPR"]]
    latest_cm = None

    for exp in experiments:
        res = db.query(ExperimentResult).filter(ExperimentResult.experiment_id == exp.id).order_by(ExperimentResult.id.desc()).first()
        if res:
            comp_rows.append({"name": exp.name, "pr_auc": res.pr_auc, "f1_score": res.f1_score})
            latest_cm = res.confusion_matrix
            table_data.append(
                [
                    exp.name[:18],
                    exp.algorithm,
                    exp.feature_mode,
                    exp.imbalance_strategy,
                    f"{res.precision:.3f}",
                    f"{res.recall:.3f}",
                    f"{res.f1_score:.3f}",
                    f"{res.pr_auc:.3f}",
                    f"{res.mcc:.3f}",
                    f"{res.fpr:.4f}",
                ]
            )

    if len(table_data) > 1:
        tbl = Table(table_data, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 10))

        comp_chart = _create_comparison_chart(comp_rows, settings.REPORTS_DIR / f"tmp_comp_{ts}.png")
        if comp_chart and comp_chart.exists():
            story.append(RLImage(str(comp_chart), width=6.2 * inch, height=3.0 * inch))

    if latest_cm:
        cm_chart = _create_confusion_chart(latest_cm, settings.REPORTS_DIR / f"tmp_cm_{ts}.png")
        story.append(RLImage(str(cm_chart), width=3.8 * inch, height=2.9 * inch))

    # 14-17. SHAP, Observations, Limitations, Conclusion
    story.append(Paragraph("5. Explainability (SHAP), Observations, Limitations & Conclusion", h2))
    story.append(
        Paragraph(
            "SHAP TreeExplainer/LinearExplainer decomposes individual fraud probabilities into additive feature attributions across "
            "PCA components and causal temporal-contextual signals. SHAP quantifies model feature contributions and does not establish legal proof of fraud. "
            "Limitations: The European Credit Card dataset lacks cardholder IDs, limiting per-customer behavioural profiling; supervised drift detectors "
            "require delayed ground-truth verification before model retraining. Conclusion: Combining strictly causal temporal-contextual features "
            "with drift-triggered gated adaptation and SHAP explainability improves fraud detection resilience under non-stationary distributions.",
            body,
        )
    )

    doc.build(story)

    rec = ReportRecord(
        title=report_title[:200],
        report_type="research_pdf",
        file_path=str(pdf_path),
        file_blob=pdf_path.read_bytes(),
        experiment_id=experiment_id,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def generate_experiments_csv_report(db: Session, title: Optional[str] = None) -> ReportRecord:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    csv_path = settings.REPORTS_DIR / f"experiments_export_{ts}.csv"

    experiments = db.query(Experiment).order_by(Experiment.id.desc()).all()
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "experiment_id",
                "code",
                "name",
                "algorithm",
                "feature_mode",
                "imbalance_strategy",
                "drift_detector",
                "adaptation_strategy",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "pr_auc",
                "roc_auc",
                "mcc",
                "fpr",
                "training_time_sec",
                "inference_latency_ms",
            ]
        )
        for exp in experiments:
            res = db.query(ExperimentResult).filter(ExperimentResult.experiment_id == exp.id).order_by(ExperimentResult.id.desc()).first()
            if res:
                writer.writerow(
                    [
                        exp.id,
                        exp.experiment_code,
                        exp.name,
                        exp.algorithm,
                        exp.feature_mode,
                        exp.imbalance_strategy,
                        exp.drift_detector,
                        exp.adaptation_strategy,
                        res.accuracy,
                        res.precision,
                        res.recall,
                        res.f1_score,
                        res.pr_auc,
                        res.roc_auc,
                        res.mcc,
                        res.fpr,
                        res.training_time_sec,
                        res.inference_latency_ms,
                    ]
                )

    rec = ReportRecord(
        title=title or f"Experimental Benchmark Export ({ts})",
        report_type="experiment_csv",
        file_path=str(csv_path),
        file_blob=csv_path.read_bytes(),
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec


def generate_transaction_pdf_report(db: Session, transaction_id: int) -> ReportRecord:
    tx = db.query(Transaction).filter(Transaction.id == transaction_id).first()
    if not tx:
        raise ValueError(f"Transaction {transaction_id} not found.")
    pred = db.query(Prediction).filter(Prediction.transaction_id == tx.id).order_by(Prediction.id.desc()).first()

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    pdf_path = settings.REPORTS_DIR / f"tx_investigation_{tx.id}_{ts}.pdf"

    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
    story: List[Any] = [
        Paragraph(f"Transaction Investigation Report: {tx.tx_external_id}", styles["Heading1"]),
        Paragraph(f"Transaction Time (s): {tx.time_seconds} | Amount: {tx.amount:.2f} | Actual Label: {tx.actual_class}", styles["BodyText"]),
        Spacer(1, 8),
    ]
    if pred:
        story.append(
            Paragraph(
                f"Predicted Class: {pred.predicted_class} | Fraud Probability: {pred.fraud_probability * 100:.2f}% | "
                f"Risk Level: {pred.risk_level} | Latency: {pred.prediction_latency_ms} ms",
                styles["BodyText"],
            )
        )
        story.append(Spacer(1, 6))
        story.append(Paragraph(pred.explanation_summary or "", styles["BodyText"]))

    doc.build(story)
    rec = ReportRecord(
        title=f"Investigation Report - {tx.tx_external_id}",
        report_type="transaction_pdf",
        file_path=str(pdf_path),
        file_blob=pdf_path.read_bytes(),
        transaction_id=tx.id,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    return rec
