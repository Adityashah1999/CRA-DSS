"""Evidence-informed prompts for human-led prevention review."""

import streamlit as st

PATHWAYS = (
    "https://www.worldbank.org/en/topic/fragilityconflictviolence/publication/"
    "pathways-for-peace-inclusive-approaches-to-preventing-violent-conflict"
)
MEDIATION = "https://peacemaker.un.org/en/documents/united-nations-guidance-effective-mediation"


@st.fragment
def show_review(country_id: int | None, target_year: int | None) -> None:
    st.subheader("Human review")
    st.write(
        "Use these discussion prompts alongside independent, locally informed evidence. "
        "They apply across probability bands, including cases with unavailable predictions."
    )
    st.info(
        "Human review is required before any decision. Retrospective probabilities and SHAP "
        "contributions describe models. Evidence of intervention effectiveness comes from a "
        "separate research and local assessment process."
    )
    acknowledged = st.checkbox(
        "I understand the limits of the model and will apply independent human review.",
        key=f"review-{country_id}-{target_year}",
    )
    if not acknowledged:
        st.caption("Acknowledge the review requirement to open the discussion prompts.")
        return

    with st.container(border=True):
        st.markdown("#### Local evidence and inclusion")
        st.write(
            "What independent evidence supports or challenges the historical signal? "
            "Which affected groups and locally led prevention efforts are represented "
            "in that evidence, and whose perspectives are missing?"
        )
        st.markdown(f"[UN and World Bank · Pathways for Peace (2018)]({PATHWAYS})")

    with st.container(border=True):
        st.markdown("#### Dialogue and mediation context")
        st.write(
            "Where local actors are already considering dialogue, what is known about "
            "the parties’ consent, participation by affected groups, and local ownership?"
        )
        st.markdown(f"[United Nations · Guidance for Effective Mediation (2012)]({MEDIATION})")
