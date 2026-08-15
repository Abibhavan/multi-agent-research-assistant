🔎 Multi-Agent Research Assistant
---
A multi-agent AI research assistant that uses a local Qwen3-8B model, LangGraph, web search, and web crawling to perform structured research on complex questions.
Instead of relying on a single LLM response, the system divides the research process between specialized agents: Planner → Researcher → Critic → Writer.
The project is designed with a strong focus on research depth, modularity, structured outputs, and controlled GPU usage.
---
🚀 Overview
Given a complex research question, the system automatically:
Understands the user's research goal.
Breaks the goal into a small number of focused research tasks.
Searches the web for relevant information.
Crawls selected sources.
Produces structured research findings.
Evaluates the findings using a Critic agent.
Generates a comprehensive final report.
High-Level Architecture
```text
User Query
    │
    ▼
 Planner
    │
    ▼
Research Tasks
    │
    ▼
 Researcher
    │
    ├── Web Search
    └── Web Crawling
    │
    ▼
  Critic
    │
    ▼
  Writer
    │
    ▼
Final Research Report
```
---
<img width="2986" height="1520" alt="image" src="https://github.com/user-attachments/assets/8fab4084-1eb8-441e-b5a6-968577aa3eb8" />
<img width="2774" height="1298" alt="image" src="https://github.com/user-attachments/assets/79cc400d-1c8d-46d8-ae7f-40cbddfc5e37" />
<img width="2890" height="1694" alt="image" src="https://github.com/user-attachments/assets/85a1ea0a-49c7-436d-9f3a-d1edafaa2543" />


---
✨ Features
---
- Multi-agent AI research architecture
- Automatic research task decomposition
- Maximum of four research tasks
- Web search using DDGS
- Web page crawling and content extraction
- Source selection before crawling
- Structured research findings
- Research quality evaluation
- Critic agent for identifying gaps and weaknesses
- Structured final report generation
- LangGraph workflow orchestration
- Pydantic data validation
- Local Qwen3-8B model
- 4-bit BitsAndBytes quantization
- Shared LLM instance across agents
- Input and output token limits
- GPU-aware inference
- Streamlit interface for local usage
- Gradio interface for deployment
- Hugging Face Spaces deployment
- Hugging Face ZeroGPU support
- Resource-conscious architecture
---
🧠 Multi-Agent Architecture
The system consists of four specialized agents.
1. Planner Agent
The Planner is responsible for understanding the user's research goal and converting it into a small number of focused research tasks.
For example:
```text
User Query:

How does a Mars rover work?
```
The Planner can generate:
```text
Research Goal:
Understand the functioning of a Mars rover.

Tasks:

1. Mars Rover Components
2. Rover Navigation System
3. Communication and Data Transmission
```
The number of tasks is intentionally limited.
This prevents the system from creating excessive work and helps control:
LLM inference calls
GPU usage
Research time
Web requests
Context size
---
2. Researcher Agent
The Researcher performs the actual information gathering.
For every research task, it:
Generates a search query.
Searches the web.
Retrieves search results.
Selects relevant sources.
Crawls selected pages.
Extracts useful content.
Uses the LLM to synthesize the findings.
The Researcher uses:
DDGS for web search
Requests for HTTP requests
BeautifulSoup for HTML parsing
The local LLM for research synthesis
A simplified flow is:
```text
Research Task
     │
     ▼
Generate Search Query
     │
     ▼
Web Search
     │
     ▼
Search Results
     │
     ▼
Select Sources
     │
     ▼
Crawl Sources
     │
     ▼
Extract Content
     │
     ▼
LLM Research Synthesis
     │
     ▼
Structured Findings
```
---
3. Critic Agent
The Critic evaluates the research collected by the Researcher.
It checks the findings for issues such as:
Missing information
Weak evidence
Insufficient coverage
Contradictions
Research gaps
Areas requiring additional investigation
The Critic provides an additional quality-control stage before the final answer is generated.
---
4. Writer Agent
The Writer is responsible for turning the research into the final user-facing report.
It receives:
Original user query
Research plan
Research findings
Critic evaluation
and produces a structured report containing:
Title
Executive summary
Detailed report
Key takeaways
Sources
---
🔄 LangGraph Workflow
The multi-agent workflow is implemented using LangGraph.
The main workflow is:
```text
START
  │
  ▼
Planner
  │
  ▼
Researcher
  │
  ▼
Critic
  │
  ▼
Writer
  │
  ▼
END
```
The workflow maintains shared state between the agents.
The state contains information such as:
```text
User Query
Research Goal
Research Plan
Current Task
Completed Tasks
Research Findings
Critic Evaluation
Final Report
```
This allows each stage to consume the output of the previous stage without requiring the agents to maintain separate state.
---
🤖 Language Model
The current implementation uses:
```text
Qwen/Qwen3-8B
```
from Hugging Face.
The model is loaded using:
Hugging Face Transformers
AutoTokenizer
AutoModelForCausalLM
BitsAndBytesConfig
4-bit quantization
The model is loaded once and reused by all agents.
This is important because loading a separate model for every agent would require significantly more GPU memory.
The architecture is therefore:
```text
                         Qwen3-8B
                            │
                     Shared LLM Instance
                            │
          ┌─────────────────┼─────────────────┐
          │                 │                 │
          ▼                 ▼                 ▼
       Planner          Researcher         Critic
                                                │
                                                ▼
                                             Writer
```
---
⚡ Model Quantization
The model uses 4-bit quantization to reduce memory requirements.
The current configuration uses:
```text
4-bit loading
NF4 quantization
Double quantization
FP16 compute
Automatic device mapping
```
This allows the 8B parameter model to run within substantially lower GPU memory than a full-precision version.
---
🧩 Resource Optimization
Resource usage is a major design consideration of this project.
The goal is not simply to create as many agents as possible, but to create enough specialized work to provide meaningful research depth without unnecessarily increasing model and GPU usage.
The system therefore limits:
Number of research tasks
Number of search results
Number of crawled pages
Amount of content extracted
Input context length
Generated output length
Number of model instances
Shared Model
Instead of:
```text
Planner    → Model A
Researcher → Model B
Critic     → Model C
Writer     → Model D
```
the system uses:
```text
             ┌──────────────┐
             │   Qwen3-8B   │
             │ Shared Model │
             └──────┬───────┘
                    │
       ┌────────────┼────────────┐
       ▼            ▼            ▼
    Planner     Researcher     Critic
                                  │
                                  ▼
                               Writer
```
This reduces memory consumption.
Maximum Research Tasks
The Planner is intentionally constrained to a maximum of four tasks.
This provides enough decomposition for complex questions while preventing the workflow from exploding into a large number of expensive LLM calls.
---
🌐 Web Research
The Researcher uses web search and crawling tools.
Web Search
Search is performed using:
```text
DDGS
```
The search process retrieves multiple results and allows the Researcher to select relevant sources.
Web Crawling
Selected sources are crawled using:
```text
Requests
BeautifulSoup
```
The crawler also limits:
Request timeout
Maximum content size
Number of pages processed
This prevents extremely large web pages from unnecessarily consuming model context.
---
📦 Structured Outputs
The project uses Pydantic models to validate structured information produced by the agents.
This is particularly important because local LLMs can occasionally produce malformed JSON or incomplete structured output.
The validation layer helps ensure that:
```text
LLM Output
    │
    ▼
JSON Extraction
    │
    ▼
Pydantic Validation
    │
    ▼
Structured Application State
```
is maintained throughout the workflow.
---
📁 Project Structure
```text
multi-agent-research-assistant/
│
├── README.md
├── requirements.txt
├── .gitignore
├── hf_app.py
│
├── app/
│   │
│   ├── agents/
│   │   ├── planner.py
│   │   ├── researcher.py
│   │   ├── critic.py
│   │   └── writer.py
│   │
│   ├── graph/
│   │   ├── state.py
│   │   └── workflow.py
│   │
│   ├── llm/
│   │   └── local_llm.py
│   │
│   ├── models/
│   │   └── schemas.py
│   │
│   └── tools/
│       ├── search.py
│       └── crawler.py
│
├── ui/
│   ├── streamlit_app.py
│   └── gradio_app.py
│
├── notebooks/
│   └── multi_agent_research_assistant.ipynb
│
├── evaluation/
│
└── tests/
```
---
🛠️ Tech Stack
- Component	Technology
- Programming Language	Python
- LLM	Qwen/Qwen3-8B
- Model Framework	Hugging Face Transformers
- Quantization	BitsAndBytes
- Agent Orchestration	LangGraph
- Structured Validation	Pydantic
- Web Search	DDGS
- Web Requests	Requests
- HTML Parsing	BeautifulSoup
- Local UI	Streamlit
- Deployment UI	Gradio
- Cloud Platform	Hugging Face Spaces
- GPU Infrastructure	Hugging Face ZeroGPU
---
💻 Local Installation
1. Clone the repository
```bash
git clone https://github.com/Abibhavan/multi-agent-research-assistant.git
```
Move into the project directory:
```bash
cd multi-agent-research-assistant
```
---
2. Create a Python environment
Using Conda:
```bash
conda create -n multi-agent python=3.12
```
Activate it:
```bash
conda activate multi-agent
```
Alternatively, using Python virtual environments:
```bash
python -m venv .venv
```
On Windows:
```powershell
.venv\Scripts\activate
```
---
3. Install dependencies
Install the project dependencies:
```bash
pip install -r requirements.txt
```
For the Gradio interface:
```bash
pip install gradio spaces
```
---
🖥️ Running the Local Application
The project contains a Streamlit interface for local development.
Run:
```bash
streamlit run ui/streamlit_app.py
```
Streamlit will provide a local URL that can be opened in a browser.
The Streamlit UI communicates with the same underlying multi-agent research workflow.
---
🌐 Hugging Face Spaces Deployment
The project also contains a Gradio interface designed for deployment on Hugging Face Spaces.
The deployment entry point is:
```text
hf_app.py
```
The Gradio UI is:
```text
ui/gradio_app.py
```
The deployment flow is:
```text
Hugging Face Space
        │
        ▼
    hf_app.py
        │
        ▼
 Gradio Interface
        │
        ▼
 ResearchWorkflow
        │
        ├── Planner
        ├── Researcher
        ├── Critic
        └── Writer
        │
        ▼
     Qwen3-8B
        │
        ▼
     ZeroGPU
```
The model is downloaded from Hugging Face when the Space starts.
The model itself is not stored in the Git repository.
---
⚡ ZeroGPU
The project uses Hugging Face ZeroGPU for cloud inference.
The LLM generation function is wrapped using:
```python
@spaces.GPU(...)
```
This allows GPU resources to be allocated when model inference is required rather than maintaining a dedicated GPU instance.
The intended architecture is:
```text
Web Search
    │
    └── CPU

Web Crawling
    │
    └── CPU

LLM Generation
    │
    └── ZeroGPU
```
This is particularly useful for a project that needs to remain within limited/free cloud GPU resources.
ZeroGPU Quota
Free ZeroGPU usage is subject to Hugging Face quota limits.
A single research request can involve multiple LLM calls:
```text
Planner
   ↓
Researcher
   ↓
Critic
   ↓
Writer
```
Therefore, complex research queries can consume GPU quota relatively quickly.
The project is designed to reduce this usage through:
Limited research tasks
Token limits
Shared model instance
Quantization
Controlled source crawling
GPU allocation around inference
---
🔐 Security
Do not commit credentials or secrets to the repository.
Never commit:
```text
.env
API keys
HF tokens
Access tokens
Passwords
Model credentials
```
Use environment variables or platform-provided secrets when authentication is required.
For Hugging Face Spaces, sensitive values should be stored using the Space's secret/environment-variable mechanism rather than hardcoded into the source code.
---
🧪 Example
User Query
```text
How does a Mars rover work?
```
Planner
The Planner decomposes the question:
```text
Research Goal:
Understand the functioning of a Mars rover.

Task 1:
Mars Rover Components

Task 2:
Rover Navigation System

Task 3:
Communication and Data Transmission
```
Researcher
The Researcher searches for information related to each task.
For example:
```text
Task 1
   │
   ▼
Web Search
   │
   ▼
Relevant Sources
   │
   ▼
Source Crawling
   │
   ▼
Research Findings
```
Critic
The Critic evaluates whether the research sufficiently answers the question and identifies potential gaps.
Writer
The Writer combines everything into a final report.
The final report can contain:
```text
How Does a Mars Rover Work?

Executive Summary

1. Key Components
2. Navigation and Terrain Exploration
3. Communication with Earth

Key Takeaways

Sources
```
---
📊 Example Workflow
For a question such as:
```text
How does a Mars rover work?
```
the complete process is:
```text
User
 │
 ▼
"What is the user actually asking?"
 │
 ▼
Planner
 │
 ├── Components
 ├── Navigation
 └── Communication
 │
 ▼
Researcher
 │
 ├── Search
 ├── Source Selection
 ├── Crawling
 └── Synthesis
 │
 ▼
Research Findings
 │
 ▼
Critic
 │
 ├── Check coverage
 ├── Identify gaps
 └── Evaluate findings
 │
 ▼
Writer
 │
 ├── Executive Summary
 ├── Detailed Report
 ├── Key Takeaways
 └── Sources
 │
 ▼
Final Answer
```
---
📚 Design Goals
The project is built around four primary goals:
1. Research Depth
Use specialized agents instead of relying on one LLM response.
2. Controlled Complexity
Limit the number of research tasks so the workflow does not create unnecessary work.
3. Resource Efficiency
Reuse the same model and control GPU-intensive operations.
4. Modularity
Keep the Planner, Researcher, Critic, Writer, tools, workflow, model, and UI as independent components.
---
👨‍💻 Author
Abibhavan Shaktivel Kumar
GitHub:
https://github.com/Abibhavan
---
⭐ Project Goal
The goal of this project is to build a practical multi-agent research system capable of performing deeper web-based research while maintaining control over:
Research task count
LLM calls
GPU usage
Context size
Source retrieval
Output quality
The project demonstrates how specialized AI agents can be orchestrated into a complete research pipeline using local LLM inference, LangGraph, web research tools, structured outputs, and cloud GPU infrastructure.
