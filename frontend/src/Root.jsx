import React, { useEffect, useState } from 'react';
import App from './App.jsx';
import AuthPage from './AuthPage.jsx';
import AdminDashboard from './AdminDashboard.jsx';

// Tiny hash router: #/login, #/signup, #/ (main app), #/admin
function currentRoute() {
  return window.location.hash.replace(/^#/, '') || '/';
}

function navigate(route) {
  if (currentRoute() !== route) window.location.hash = route;
}

export default function Root() {
  const [user, setUser] = useState(null);
  const [checking, setChecking] = useState(true);
  const [route, setRoute] = useState(currentRoute());

  useEffect(() => {
    const onHash = () => setRoute(currentRoute());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  // Restore an existing session (the session cookie is HttpOnly, so ask the server)
  useEffect(() => {
    fetch('/api/auth/me')
      .then(res => (res.ok ? res.json() : null))
      .then(data => setUser(data?.user || null))
      .catch(() => setUser(null))
      .finally(() => setChecking(false));
  }, []);

  const handleAuthed = (u) => {
    setUser(u);
    navigate(u.role === 'admin' ? '/admin' : '/');
  };

  const handleSessionExpired = () => {
    setUser(null);
    navigate('/login');
  };

  const handleLogout = async () => {
    try {
      await fetch('/api/auth/logout', { method: 'POST' });
    } catch {
      /* ignore network errors - we log out locally either way */
    }
    handleSessionExpired();
  };

  if (checking) {
    return (
      <div className="auth-shell">
        <div className="auth-loading"><div className="spinner" /> Checking your session...</div>
      </div>
    );
  }

  if (!user) {
    return (
      <AuthPage
        mode={route === '/signup' ? 'signup' : 'login'}
        onSwitchMode={(mode) => navigate(mode === 'signup' ? '/signup' : '/login')}
        onAuthed={handleAuthed}
      />
    );
  }

  if (route === '/admin' && user.role === 'admin') {
    return (
      <AdminDashboard
        user={user}
        onLogout={handleLogout}
        onOpenApp={() => navigate('/')}
        onSessionExpired={handleSessionExpired}
      />
    );
  }

  return (
    <App
      user={user}
      onLogout={handleLogout}
      onOpenAdmin={user.role === 'admin' ? () => navigate('/admin') : undefined}
      onSessionExpired={handleSessionExpired}
    />
  );
}
