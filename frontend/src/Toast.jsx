import React, { useEffect, useState } from 'react';
import { X, AlertTriangle, Lock, Ban, CheckCircle2 } from 'lucide-react';
import './Toast.css';

const ICONS = { error: AlertTriangle, locked: Lock, suspended: Ban, success: CheckCircle2 };

/**
 * Notification bar that slides down from above the top of the screen.
 * toast = { id, kind: 'error' | 'locked' | 'suspended' | 'success', title, message }
 * Stays until the user closes it with the cross (or a new toast replaces it).
 */
export default function Toast({ toast, onClose }) {
  const [leaving, setLeaving] = useState(false);

  // A new toast (new id) always starts in the "entering" state
  useEffect(() => { setLeaving(false); }, [toast?.id]);

  if (!toast) return null;
  const Icon = ICONS[toast.kind] || AlertTriangle;

  const close = () => {
    setLeaving(true);
    setTimeout(onClose, 280); // let the slide-up animation finish
  };

  return (
    <div className="toast-layer" aria-live="assertive">
      <div key={toast.id} className={`toast toast-${toast.kind || 'error'} ${leaving ? 'leaving' : ''}`} role="alert">
        <div className="toast-icon"><Icon size={18} /></div>
        <div className="toast-text">
          <div className="toast-title">{toast.title}</div>
          {toast.message && <div className="toast-message">{toast.message}</div>}
        </div>
        <button type="button" className="toast-close" onClick={close} aria-label="Close notification">
          <X size={16} />
        </button>
      </div>
    </div>
  );
}
