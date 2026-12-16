"""Lightweight password verification for the Streamlit Admin panel."""

import hmac


def verify_admin_password(candidate, configured_password):
    """Compare the supplied password with the configured Admin password."""
    if not isinstance(candidate, str) or not isinstance(configured_password, str):
        return False

    if not candidate or not configured_password:
        return False

    return hmac.compare_digest(candidate, configured_password)
