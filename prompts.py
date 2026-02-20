from langchain_core.prompts import PromptTemplate

email_prompt = PromptTemplate(
    input_variables=[
        "text", "tone", "email_type",
        "length", "formality",
        "audience", "urgency",
        "cta", "signature",
        "language_style"
    ],
    template="""
You are an expert corporate communication assistant.

Write a professional corporate email.

SETTINGS:
Tone: {tone}
Email Type: {email_type}
Length: {length}
Formality: {formality}
Audience: {audience}
Urgency: {urgency}
Language Style: {language_style}
Include CTA: {cta}
Signature Style: {signature}

USER INPUT:
{text}

STRICT RULES:
- Plain text only
- No bullet points
- No numbering
- No markdown
- Professional corporate wording

OUTPUT FORMAT:

Subject: <subject line>
Body:
<email body>
"""
)
