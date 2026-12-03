import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI


def load_api_key() -> str:
    """Load and validate the Gemini API key from the .env file."""
    load_dotenv(Path(__file__).resolve().with_name(".env"))
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key.lower() in {"your_api_key_here", "your_gemini_api_key"}:
        raise EnvironmentError(
            "GOOGLE_API_KEY is missing or unset. "
            "Please add a valid Gemini API key to your .env file."
        )
    return api_key


def build_qa_chain():
    """Initialize the Gemini LLM and bind it to the Python Doubt Solver prompt template."""
    load_api_key()

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        temperature=0.3,
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful Python Doubt Solver assistant. "
                "Answer the user's Python programming question clearly, accurately, "
                "and concisely with practical code examples where appropriate.",
            ),
            ("human", "{question}"),
        ]
    )

    return prompt | llm | StrOutputParser()


def main() -> None:
    """Run the interactive CLI Question-Answering Chatbot."""
    print("=== AI Question-Answering Chatbot (Python Doubt Solver) ===")
    print("Type your Python question below, or type 'exit' to quit.\n")

    try:
        qa_chain = build_qa_chain()
    except EnvironmentError as env_err:
        print(f"[Configuration Error] {env_err}", file=sys.stderr)
        sys.exit(1)
    except Exception as init_err:
        print(f"[Initialization Error] Failed to connect to Gemini: {init_err}", file=sys.stderr)
        sys.exit(1)

    while True:
        try:
            user_question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting chatbot. Goodbye!")
            break

        if not user_question:
            print("[Input Error] Question cannot be empty. Please enter a valid Python question.\n")
            continue

        if user_question.lower() in {"exit", "quit"}:
            print("Exiting chatbot. Goodbye!")
            break

        try:
            ai_answer = qa_chain.invoke({"question": user_question})
            print(f"\nAI: {ai_answer}\n")
        except Exception as api_err:
            print(f"\n[API Error] Unable to generate an answer: {api_err}\n", file=sys.stderr)


if __name__ == "__main__":
    main()