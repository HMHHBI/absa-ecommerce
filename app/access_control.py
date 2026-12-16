"""Access control and structured sidebar layout."""

import streamlit as st

from src.experiments.admin_auth import verify_admin_password


def render_sidebar_header():
    """Render sidebar branding and layout styling."""

    st.markdown(
        """
        <style>
        /* Sidebar occupies the full viewport */
        [data-testid="stSidebar"] {
            height: 100vh !important;
            min-height: 100vh !important;
        }

        /* Compact native header with two-level branding */
        [data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
            position: relative !important;
            height: 76px !important;
            min-height: 76px !important;
            margin-bottom: 0 !important;
        }

        [data-testid="stSidebar"] [data-testid="stSidebarHeader"]::before {
            content: "ABSA Dashboard";
            position: absolute;
            left: 1rem;
            top: 13px;
            font-size: 1.1rem;
            font-weight: 750;
            line-height: 1.3;
            color: var(--text-color);
            pointer-events: none;
        }

        [data-testid="stSidebar"] [data-testid="stSidebarHeader"]::after {
            content: "Aspect-Based Sentiment Analysis";
            position: absolute;
            left: 1rem;
            top: 40px;
            font-size: 0.72rem;
            font-weight: 400;
            line-height: 1.3;
            color: var(--text-color);
            opacity: 0.7;
            pointer-events: none;
        }

        /* Hide the separate branding container */
        [data-testid="stSidebar"] .st-key-sidebar-header {
            display: none !important;
        }

        /* Full sidebar viewport */
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            height: 100% !important;
            display: flex !important;
            flex-direction: column !important;
            overflow: hidden !important;
        }

        /* Content area receives remaining height */
        [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
            flex: 1 1 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            padding-bottom: 0 !important;
            overflow: hidden !important;
        }

        /* Inner wrapper */
        [data-testid="stSidebarUserContent"] > div {
            height: 100% !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
        }

        /* Main Streamlit vertical block */
        [data-testid="stSidebarUserContent"]
        > div > [data-testid="stVerticalBlock"] {
            flex: 1 1 0 !important;
            height: 100% !important;
            min-height: 0 !important;
            display: flex !important;
            flex-direction: column !important;
        }

        /* Header */
        [data-testid="stSidebar"] [data-testid="stLayoutWrapper"]:has(
            > .stVerticalBlock.st-key-sidebar-header
        ) {
            flex: 0 0 auto !important;
        }

        /* Navigation takes remaining space and scrolls independently */
        [data-testid="stSidebar"] [data-testid="stLayoutWrapper"]:has(
            > .stVerticalBlock.st-key-sidebar-navigation
        ) {
            flex: 1 1 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            overflow-y: auto !important;
            overflow-x: hidden !important;
        }

        [data-testid="stSidebar"] .st-key-sidebar-navigation {
            min-height: 0 !important;
        }

        /* Footer */
        [data-testid="stSidebar"] [data-testid="stLayoutWrapper"]:has(
            > .stVerticalBlock.st-key-sidebar-footer
        ) {
            flex: 0 0 auto !important;
            margin-top: auto !important;
            background: var(--secondary-background-color);
            border-top: 1px solid var(--border-color);
            padding-top: 0.75rem;
            margin-bottom: 8px !important;
        }

        [data-testid="stSidebar"] .st-key-sidebar-navigation button {
            border-radius: 0.5rem;
            min-height: 2.65rem;
            text-align: left;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar.container(key="sidebar-header"):
        st.markdown("## ABSA Dashboard")
        st.caption("Aspect-Based Sentiment Analysis")


def render_sidebar_footer():
    """Render account controls at the bottom of the sidebar."""

    mode = st.session_state.get("application_mode", "End User")

    with st.sidebar.container(key="sidebar-footer"):
        st.caption("ACCOUNT")

        if mode == "End User":
            if st.button(
                "Admin Login",
                key="sidebar_admin_login",
                width="stretch",
                icon=":material/admin_panel_settings:",
            ):
                st.session_state.application_mode = "Admin"
                st.rerun()

        elif st.session_state.get("admin_authenticated", False):
            st.success("Admin authenticated")

            if st.button(
                "Admin Logout",
                key="sidebar_admin_logout",
                width="stretch",
                icon=":material/logout:",
            ):
                st.session_state.admin_authenticated = False
                st.session_state.application_mode = "End User"
                st.rerun()

        else:
            st.caption("Administrator authentication required")

            if st.button(
                "Back to End User",
                key="sidebar_back_to_user",
                width="stretch",
            ):
                st.session_state.application_mode = "End User"
                st.rerun()


def render_sidebar_navigation(label, options, key):
    """Render theme-aware navigation buttons."""

    st.markdown(f"**{label}**")

    if key not in st.session_state:
        st.session_state[key] = options[0]

    if st.session_state[key] not in options:
        st.session_state[key] = options[0]

    selected = st.session_state[key]

    for index, option in enumerate(options):
        if st.button(
            option,
            key=f"{key}_button_{index}",
            type="primary" if selected == option else "secondary",
            width="stretch",
        ):
            st.session_state[key] = option
            st.rerun()

    return st.session_state[key]


def render_access_gate():
    """Enforce Admin authentication."""

    if "admin_authenticated" not in st.session_state:
        st.session_state.admin_authenticated = False

    if "application_mode" not in st.session_state:
        st.session_state.application_mode = "End User"

    mode = st.session_state.application_mode

    if mode == "End User":
        st.session_state.admin_authenticated = False
        return "user"

    if st.session_state.admin_authenticated:
        return "admin"

    st.title("Admin Authentication")
    st.info("Enter the administrator password to access model management.")

    with st.form("admin_login_form"):
        password = st.text_input("Admin Password", type="password")
        submitted = st.form_submit_button("Login")

    if submitted:
        try:
            configured_password = st.secrets["admin"]["password"]
        except (KeyError, FileNotFoundError):
            st.error(
                "Admin password is not configured. "
                "Set it in .streamlit/secrets.toml."
            )
            return None

        if verify_admin_password(password, configured_password):
            st.session_state.admin_authenticated = True
            st.rerun()
        else:
            st.error("Incorrect Admin password.")

    return None
