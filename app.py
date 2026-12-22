import gradio as gr

from llm import LLMError, ask
from retrieval import search

SYSTEM_PROMPT = (
    "You draft environmental impact assessment reports. Use the reference projects only for "
    "comparison and say when you do. State your assumptions, and do not invent measurements, "
    "laws or permits. The sections are: Project summary, Expected impacts, Comparison with "
    "similar projects, Mitigation measures, Compliance points to check, Missing information."
)
EXAMPLES = [
    "A 5 sq km residential development near a river, with 2,000 homes.",
    "An industrial plant that uses 4,000 liters of water per day.",
]


def generate_report(details: str) -> tuple[str, str]:
    if not details.strip():
        raise gr.Error("Describe the project first.")
    references = "\n".join(f"- {document}" for document in search(details))
    prompt = f"Reference projects:\n{references}\n\nProject to assess:\n{details}"
    try:
        return ask(prompt, system=SYSTEM_PROMPT), references
    except LLMError as error:
        raise gr.Error(str(error)) from error


with gr.Blocks(title="Environmental Impact Assistant") as demo:
    gr.Markdown(
        "# 🌍 Environmental Impact Assistant\n"
        "Describe a project to get a first draft of an environmental impact assessment, "
        "based on similar projects in the dataset. An expert must review the draft."
    )
    details_input = gr.Textbox(label="Project details", lines=5)
    gr.Examples(EXAMPLES, inputs=details_input)
    button = gr.Button("Generate report", variant="primary")
    report_output = gr.Markdown(label="Report")
    with gr.Accordion("Reference projects used", open=False):
        references_output = gr.Markdown()
    button.click(generate_report, details_input, [report_output, references_output])

if __name__ == "__main__":
    demo.launch()
