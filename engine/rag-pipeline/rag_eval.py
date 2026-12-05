import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from pydantic import ValidationError

# The judge is a large local model and makes many sequential calls; DeepEval's default
# per-attempt timeout is too short. Must be set before deepeval is imported.
os.environ.setdefault("DEEPEVAL_PER_ATTEMPT_TIMEOUT_SECONDS_OVERRIDE", "1800")

from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRelevancyMetric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from huggingface_hub import login
from json_repair import repair_json
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline
from openpyxl import Workbook, load_workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment

import rag_npy

JUDGE_MODEL_NAME = "google/gemma-4-26B-A4B-it"  # gated model
JUDGE_MAX_NEW_TOKENS = 4096  # judge answers are JSON verdicts
JUDGE_ATTEMPTS = 5  # tries per judge call if the reply is not valid JSON

load_dotenv()
login(token=os.getenv("HF_TOKEN"))

def build_judge_llm():
    hf_pipeline = HuggingFacePipeline.from_model_id(
        model_id=JUDGE_MODEL_NAME,
        task="text-generation",
        device_map="auto",
        model_kwargs={"dtype": "bfloat16"},
        pipeline_kwargs={
            "max_new_tokens": JUDGE_MAX_NEW_TOKENS,
            "do_sample": False,
            "return_full_text": False,
        },
    )
    return ChatHuggingFace(llm=hf_pipeline)


def _patch_missing(data, errors):
    """Fill free-text fields the judge forgot (e.g. a verdict's 'statement') so one sloppy
    verdict doesn't discard the whole metric. Returns True if anything was patched."""
    patched = False
    for err in errors:
        if err["type"] != "missing" or err["loc"][-1] not in ("statement", "reason"):
            continue
        try:
            node = data
            for key in err["loc"][:-1]:
                node = node[key]
            node[err["loc"][-1]] = ""
            patched = True
        except (KeyError, IndexError, TypeError):
            pass
    return patched
    

class HFJudge(DeepEvalBaseLLM):
    """DeepEval judge model backed by a local HuggingFace LLM (JUDGE_MODEL_NAME)."""

    def __init__(self):
        self.chat_model = build_judge_llm()

    def load_model(self):
        return self.chat_model

    def _complete(self, prompt):
        return self.chat_model.invoke(prompt).content.strip()

    def generate(self, prompt, schema=None):
        if schema is None:
            return self._complete(prompt)
        # DeepEval passes a pydantic schema when it needs structured output
        prompt += (
            "\n\nReturn ONLY a valid JSON object (no markdown, no prose) that is an INSTANCE of this "
            "JSON schema - fill in the actual values, do not repeat the schema itself "
            "(no 'properties', 'type' or 'title' keys):\n"
            + json.dumps(schema.model_json_schema())
        )
        feedback, last_error = "", None
        for _ in range(JUDGE_ATTEMPTS):
            raw = self._complete(prompt + feedback)
            try:
                data = repair_json(raw, return_objects=True)  # fixes quotes, commas, code fences, extra text
                # the model sometimes mirrors the schema shape: {"properties": {...actual values...}}
                if isinstance(data, dict) and isinstance(data.get("properties"), dict) \
                        and not set(data) & set(schema.model_fields):
                    data = data["properties"]
                # or returns just the list when the schema has a single list field
                if isinstance(data, list) and len(schema.model_fields) == 1:
                    data = {next(iter(schema.model_fields)): data}
                try:
                    return schema.model_validate(data)
                except ValidationError as ve:
                    if _patch_missing(data, ve.errors()):
                        return schema.model_validate(data)
                    raise
            except Exception as exc:
                last_error = exc
                feedback = f"\n\nYour previous reply was invalid ({exc}). Reply with ONLY the corrected JSON object."
        raise ValueError(f"Judge returned invalid JSON after {JUDGE_ATTEMPTS} attempts: {last_error}")

    async def a_generate(self, prompt, schema=None):
        return self.generate(prompt, schema)

    def get_model_name(self):
        return f"HuggingFace ({JUDGE_MODEL_NAME})"


_judge = None


def get_judge():
    """Load the judge model once and reuse it."""
    global _judge
    if _judge is None:
        _judge = HFJudge()
    return _judge


def evaluate_response(input_query, llm_output, retrieved_context):
    """Score one answer with DeepEval.

    input_query:       the user's query
    llm_output:        the LLM explanation being scored
    retrieved_context: the text the LLM was given (a string, or a list of strings)

    Returns {metric name: {"score", "reason", "passed"}}.
    """
    judge = get_judge()
    test_case = LLMTestCase(
        input=input_query,
        actual_output=llm_output,
        retrieval_context=retrieved_context if isinstance(retrieved_context, list) else [retrieved_context],
    )

    scores = {}
    for metric in (
        AnswerRelevancyMetric(model=judge, async_mode=False),
        FaithfulnessMetric(model=judge, async_mode=False),
        ContextualRelevancyMetric(model=judge, async_mode=False),
    ):
        name = metric.__name__
        try:
            # measure() on its own prints nothing (evaluate() prints a test-run summary)
            metric.measure(test_case, _show_indicator=False)
            scores[name] = {
                "score": metric.score,
                "reason": metric.reason,
                "passed": metric.is_successful(),
            }
        except Exception as exc:  # one bad judge reply no longer discards the other metrics
            scores[name] = {"score": None, "reason": f"ERROR: {exc}", "passed": False}
    return scores


def evaluate_results(query, results):
    """Add DeepEval scores to every result from rag_npy.search_exploits().
    Each result's explanation is scored against the original document the LLM was given."""
    return [
        {**r, "deepeval": evaluate_response(query, r["explanation"], r["content"])}
        for r in results
    ]


EXCEL_COLUMNS = [
    "Query", "Exploit ID", "File", "AI-Generated Explanation",
    "Answer Relevancy Score", "Answer Relevancy Reason",
    "Faithfulness Score", "Faithfulness Reason",
    "Contextual Relevancy Score", "Contextual Relevancy Reason",
    "rank-score",
]
EXCEL_WIDTHS = [40, 12, 30, 70, 12, 50, 12, 50, 12, 50, 12]
METRIC_NAMES = ["Answer Relevancy", "Faithfulness", "Contextual Relevancy"]


def print_results(query, results):
    print(f"\nQuery: {query}")
    for i, r in enumerate(results, start=1):
        print(f"\n{'=' * 60}")
        print(f"Result {i}")
        print(f"Exploit ID: {r['exploit_id']}")
        print(f"File: {r['path']}")
        print("\nAI-Generated Explanation:")
        print(r["explanation"])
        print("\nDeepEval:")
        for name, m in r["deepeval"].items():
            status = "pass" if m["passed"] else "fail"
            print(f"  {name}: {m['score']} ({status})")
            print(f"    {m['reason']}")


def read_queries(path):
    """Queries from column A (row 1 is the 'Query' header)."""
    sheet = load_workbook(path, read_only=True, data_only=True).active
    return [
        str(cell).strip()
        for (cell,) in sheet.iter_rows(min_row=2, max_col=1, values_only=True)
        if cell is not None and str(cell).strip()
    ]


def clean(value):
    return ILLEGAL_CHARACTERS_RE.sub("", value) if isinstance(value, str) else value


def result_row(query, r, scores, error="", rank_score=None):
    row = [query, r["exploit_id"], r["doc_path"], r["explanation"]]
    for name in METRIC_NAMES:
        m = scores.get(name, {})
        row += [m.get("score"), m.get("reason", error)]
    row.append(rank_score)
    return row


def run_excel(path_arg, pipeline):
    """Run every query in the spreadsheet and write one row per result to <name>_results.xlsx."""
    path = Path(path_arg)
    if not path.is_file():
        path = Path(__file__).resolve().parent / path_arg
    if not path.is_file():
        raise SystemExit(f"Could not find {path_arg}")

    queries = read_queries(path)
    out_path = path.with_name(f"{path.stem}_results.xlsx")

    wb = Workbook()
    ws = wb.active
    ws.append(EXCEL_COLUMNS)
    for col, width in zip("ABCDEFGHIJK", EXCEL_WIDTHS):
        ws.column_dimensions[col].width = width

    for n, query in enumerate(queries, start=1):
        print(f"\n[{n}/{len(queries)}] {query}")
        start_row = ws.max_row + 1
        try:
            results = rag_npy.search_exploits(query, *pipeline)
        except SystemExit as exc:  # no retrieved document found in the corpus
            ws.append([query, "", "", f"ERROR: {exc}"])
        else:
            rank_scores = rag_npy.LAST_RANK_SCORES 
            for r in results:
                try:
                    scores, error = evaluate_response(query, r["explanation"], r["content"]), ""
                except Exception as exc:  # e.g. the judge returned malformed JSON
                    scores, error = {}, f"ERROR: {exc}"
                ws.append([clean(v) for v in result_row(
                    query, r, scores, error, rank_scores.get(r["doc_path"])  
                )])
        for row in ws.iter_rows(min_row=start_row, max_row=ws.max_row):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        if ws.max_row > start_row:  # show the query once, spanning all of its result rows
            ws.merge_cells(start_row=start_row, start_column=1, end_row=ws.max_row, end_column=1)
        wb.save(out_path)  # save after every query so a long run keeps its partial results

    print(f"\nSaved {out_path}")


def main():
    arg = " ".join(sys.argv[1:]) or (
        "How can an attacker execute commands remotely through a vulnerable web application?"
    )

    pipeline = rag_npy.load_pipeline()

    if arg.lower().endswith(".xlsx"):
        run_excel(arg, pipeline)
    else:
        results = evaluate_results(arg, rag_npy.search_exploits(arg, *pipeline))
        print_results(arg, results)


if __name__ == "__main__":
    main()