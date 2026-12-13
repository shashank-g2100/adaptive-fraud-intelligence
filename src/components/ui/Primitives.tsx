import React from 'react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';
import { AlertCircle, CheckCircle2, Info, ShieldAlert } from 'lucide-react';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function Panel({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={cn('bg-white border border-slate-200 rounded-xl', className)}>
      {children}
    </div>
  );
}

export function PanelHeader({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
      <div className="min-w-0">
        <h3 className="text-sm font-semibold text-slate-900 truncate">{title}</h3>
        {subtitle && <p className="text-xs text-slate-500 mt-0.5 truncate">{subtitle}</p>}
      </div>
      {action && <div className="shrink-0">{action}</div>}
    </div>
  );
}

export function ActionButton({
  children,
  variant = 'primary',
  size = 'md',
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'danger' | 'ghost';
  size?: 'sm' | 'md';
}) {
  const styles = {
    primary: 'bg-sky-600 text-white hover:bg-sky-700 border border-sky-600 disabled:bg-sky-300 disabled:border-sky-300',
    secondary: 'bg-white text-slate-800 hover:bg-slate-50 border border-slate-300 disabled:opacity-50',
    danger: 'bg-red-600 text-white hover:bg-red-700 border border-red-600 disabled:opacity-50',
    ghost: 'bg-transparent text-slate-600 hover:text-slate-900 hover:bg-slate-100 border border-transparent',
  };
  const sizes = {
    sm: 'px-3 py-1.5 text-xs',
    md: 'px-4 py-2 text-sm',
  };

  return (
    <button
      className={cn(
        'inline-flex items-center justify-center gap-2 font-medium rounded-lg transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-sky-500',
        styles[variant],
        sizes[size],
        className
      )}
      {...props}
    >
      {children}
    </button>
  );
}

export function MetricTile({
  label,
  value,
  context,
  tone = 'neutral',
}: {
  label: string;
  value: string | number;
  context?: string;
  tone?: 'neutral' | 'good' | 'warn' | 'critical' | 'accent';
}) {
  const valTone = {
    neutral: 'text-slate-900',
    good: 'text-emerald-700',
    warn: 'text-amber-700',
    critical: 'text-red-700',
    accent: 'text-sky-700',
  }[tone];

  return (
    <div className="bg-white border border-slate-200 rounded-xl px-4 py-3.5">
      <div className="text-xs font-medium text-slate-500 truncate">{label}</div>
      <div className={cn('text-xl font-semibold mt-1 font-mono tabular-nums tracking-tight truncate', valTone)}>
        {value}
      </div>
      {context && <div className="text-xs text-slate-500 mt-1 truncate">{context}</div>}
    </div>
  );
}

export function SemanticText({
  status,
}: {
  status: string;
}) {
  const s = status.toLowerCase();
  let color = 'text-slate-700';
  let Icon = Info;

  if (s.includes('fraud') && !s.includes('false') || s === 'critical' || s === 'drift detected' || s === 'failed') {
    color = 'text-red-700';
    Icon = ShieldAlert;
  } else if (s === 'high' || s === 'warning' || s === 'medium' || s === 'pending_labels' || s === 'under investigation') {
    color = 'text-amber-700';
    Icon = AlertCircle;
  } else if (
    s === 'legitimate' ||
    s === 'low' ||
    s === 'stable' ||
    s === 'accepted' ||
    s === 'completed' ||
    s === 'adaptation completed' ||
    s === 'resolved' ||
    s === 'false positive'
  ) {
    color = 'text-emerald-700';
    Icon = CheckCircle2;
  }

  return (
    <span className={cn('inline-flex items-center gap-1.5 text-xs font-medium whitespace-nowrap', color)}>
      <Icon className="w-3.5 h-3.5 shrink-0" />
      <span>{status}</span>
    </span>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="bg-white border border-slate-200 rounded-xl p-10 text-center max-w-xl mx-auto my-8">
      <h3 className="text-base font-semibold text-slate-900">{title}</h3>
      <p className="text-sm text-slate-600 mt-2 leading-relaxed">{description}</p>
      {action && <div className="mt-5 flex justify-center">{action}</div>}
    </div>
  );
}

export function SkeletonTable({ rows = 6 }: { rows?: number }) {
  return (
    <div className="p-4 space-y-2.5">
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="h-9 bg-slate-100 rounded-md animate-pulse" />
      ))}
    </div>
  );
}

export function ErrorBanner({ message }: { message: string }) {
  return (
    <div className="bg-red-50 border border-red-200 text-red-800 rounded-xl px-4 py-3 text-sm flex items-start gap-2.5">
      <AlertCircle className="w-4 h-4 mt-0.5 shrink-0 text-red-600" />
      <span>{message}</span>
    </div>
  );
}

export function SuccessBanner({ message }: { message: string }) {
  return (
    <div className="bg-emerald-50 border border-emerald-200 text-emerald-800 rounded-xl px-4 py-3 text-sm flex items-start gap-2.5">
      <CheckCircle2 className="w-4 h-4 mt-0.5 shrink-0 text-emerald-600" />
      <span>{message}</span>
    </div>
  );
}
