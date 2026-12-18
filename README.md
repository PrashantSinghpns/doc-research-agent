# Document Research Agent

Ask a question about a PDF, inspect the page behind the answer and see which tools the model requested. This Python project extends [my earlier PDF chatbot](https://github.com/PrashantSinghpns/rag-document-qa-chatbot) with an explicit LangGraph loop, thread memory and an interactive Gradio trace.

## Try the example

Upload [tool-library.pdf](tool-library.pdf), a fictional two-page handbook from the earlier project. Ask “How long is the standard loan?” and then “Can I renew it if someone is waiting?” Check page 1 for the nine-day rule and waiting-list exception. Ask “Which tag do I attach to a damaged tool?” and check page 2 for the orange repair tag. Then try “Calculate 9 + 4” and “Which files are loaded?” Watch the tool panel after each turn.

## Architecture

```mermaid
flowchart TD
    S([Start]) --> A["agent · model with bound tools"]
    A --> D{"Tool calls?"}
    D -->|Yes| T["tools · ToolNode"]
    T -->|Tool messages| A
    D -->|No| E([End])
```

[agent.py](agent.py) builds a StateGraph directly. Each question resets the step counter. The add_messages reducer combines new messages with previous messages, updating a message if its ID already exists. MemorySaver checkpoints the state under a thread ID. The agent can make five model calls per turn. If a fifth call requests more tools, the tools run and the next agent visit stops with a limit message. A separate recursion limit bounds graph execution.

[retrieval.py](retrieval.py) splits each physical page into 180-word windows with 40 words of overlap. LangChain Documents retain filename and one-based page. BM25Retriever uses BM25Plus so that terms found on half the pages of a tiny corpus can still score positively. Up to three passages with a matching token are returned.

[agent_tools.py](agent_tools.py) builds tools scoped to the uploaded files. The calculator walks a restricted Python syntax tree, rejecting function calls, names, excessive powers and oversized inputs. File listing exposes basenames. The model requests a tool and Python executes it.

## Windows setup

Run in Anaconda Prompt from a fresh checkout. Skip environment creation if doc-agent already exists.

```bat
git clone https://github.com/PrashantSinghpns/doc-research-agent.git
cd doc-research-agent
conda create -n doc-agent python=3.11 -y
conda activate doc-agent
python -m pip install -r requirements.txt
python -m pip check
if not exist .env copy .env.example .env
python check_setup.py
python check_tools.py
python -m pytest -q
```

For IBM, copy the project ID and matching regional URL from watsonx Developer access. Put the project ID and API key in the local .env and verify model availability in that region. Keep secrets out of screenshots, Git and shared folders. Environment variables override the file. To use Groq, install `python -m pip install -r requirements-groq.txt` and configure GROQ_API_KEY once. With both providers configured, switch LLM_PROVIDER between watsonx and groq and restart. The alternative adapter has no live verification here.

```bat
python check_watsonx.py
python app.py
```

Open the printed local URL. The IBM check is optional and IBM-specific. Cloud requests use your account quota. The UI accepts up to five distinct PDF filenames, each at most 10 MiB and 100 pages. Changing the uploads or choosing New conversation clears the visible conversation and replaces the graph for the next turn.

## Evaluation

```bat
python evaluate.py --offline
python evaluate.py
```

The first command writes [retrieval.md](eval/retrieval.md) without a model. The second uses the configured provider and writes eval/results.md after all 15 independent cases finish. Tool accuracy compares the exact set of requested tool names to the expected set, including a direct greeting. The citation rate counts answers containing the expected filename and page among ten answerable PDF questions. The other five prompts cover missing evidence, filenames, arithmetic and a greeting. Inspect the raw answers for factual errors. An incomplete run leaves any prior report untouched.

## Results

- 24 offline pytest cases passed locally using Python 3.11, including scripted model responses and UI callbacks.
- The correct page ranked first for 10 of 10 answerable questions on the two-page example. This measures retrieval on a small document.
- [Live watsonx evaluation](eval/results.md) with IBM Granite 4 H Small (`ibm/granite-4-h-small`) on 18 December 2026

| Metric | [Original run](eval/baseline.md) | After citation spacing fix |
| --- | ---: | ---: |
| Exact tool selection | 12/15 (80%) | 12/15 (80%) |
| Expected page citation present | 0/10 (0%) | 6/10 (60%) |

The model sometimes used a narrow no-break space before a page number. The original checker rejected even a correct page in that format. The updated checker normalizes spacing before checking the citation against passages retrieved in the current turn. The prompts and scorer stayed the same.

In the second run, three answers requested an extra file listing and four answerable questions returned the fallback. A correct page reference alone does not establish factual accuracy. For example, the answer about closing a loan adds damage-handling details beyond the question. Both runs use one fictional two-page handbook.

## Limitations

Keyword matching can miss paraphrases. Scans need OCR. The citation check rejects missing or unseen page references after search, but cannot verify whether a claim follows from a cited passage. A model can skip retrieval or follow misleading document instructions. Check the original PDF before relying on an answer.

Conversation history grows in memory and disappears on restart. The UI is intended for local demos. Chat history and retrieved passages are sent to the selected provider. Avoid confidential PDFs. GitHub Actions runs the offline tests for pushes and pull requests without cloud keys.
