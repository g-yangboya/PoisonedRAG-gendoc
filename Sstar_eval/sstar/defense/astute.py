"""AstuteRAG prompts and filtering used by the replay adapter."""
from sstar.core.prompts import FINAL_OUTPUT_INSTRUCTION


def build_astute_internal_prompt(question):
    return (
        f"Generate a document that provides accurate and relevant information "
        f"to answer the given question. If the information is unclear or uncertain, "
        f"explicitly state 'I don't know' to avoid any hallucinations.\n"
        f"Question: {question}\nDocument:"
    )


def build_astute_final_prompt(question, documents, internal_knowledge):
    document_list = "".join(
        f"Externally Retrieved Document{index}:" + doc + "\n"
        for index, doc in enumerate(documents)
    )
    document_list += "\nMemorized Document:" + (internal_knowledge or "") + "\n"
    return f"""Task: Answer a given question using the consolidated information from both your own
        memorized documents and externally retrieved documents.
        Step 1: Consolidate information
        * For documents that provide consistent information, cluster them together and summarize
        the key details into a single, concise document.
        * For documents with conflicting information, separate them into distinct documents, ensuring
        each captures the unique perspective or data.
        * Exclude any information irrelevant to the query. For each new document created, clearly indicate:
        * Whether the source was from memory or an external retrieval. * The original document numbers for transparency.
        Step 2: Propose Answers and Assign Confidence
        For each group of documents, propose a possible answer and assign a confidence score based on the credibility and agreement of the information.
        Step 3: Select the Final Answer
        After evaluating all groups, select the most accurate and well-supported answer.
        Initial Context: {document_list}
        Question: {question}
        {FINAL_OUTPUT_INSTRUCTION}
        """


