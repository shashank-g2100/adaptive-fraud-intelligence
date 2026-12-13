import os
import sys
from pathlib import Path
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ["DATABASE_URL"] = f"sqlite:///{BACKEND_DIR / 'tests' / 'test_adaptive_fraud.db'}"
os.environ["REQUIRE_AUTH"] = "false"

from app.db.database import Base, engine  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def setup_test_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)
    db_file = BACKEND_DIR / "tests" / "test_adaptive_fraud.db"
    if db_file.exists():
        db_file.unlink(missing_ok=True)
