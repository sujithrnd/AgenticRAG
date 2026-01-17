# 🤖📚🔍 Agentic RAG

## 🚀 Overview
AI-powered **Agentci RAG** designed to autonomous agent decision-making to dynamically choose between VectorDB search and real-time web search.User can upload an dcument or url as document.

• Built an Agentic RAG system to analyze PDFs and web URLs and deliver accurate, context-aware answers
• Implemented autonomous agent decision-making to dynamically choose between VectorDB search and real-time web search
• Designed automatic recursive chunking and embedding pipelines for scalable semantic document indexing
• Applied Agentic AI design patterns (Tool Use, ReAct, Planning) to orchestrate intelligent retrieval workflows
• Architected the solu


**Flow Diagram**

![agentciRag](https://github.com/user-attachments/assets/916423e0-7a35-4179-a8be-31a8b94563d3)



**User Interface**
![alt text](image.png)

## 🛠️ Installation Guide

### **1️⃣ Clone the Repository**

```bash
git clone https://github.com/your-repo/legal-ai-agents.git
cd legal-ai-agents

pip install -r requirements.txt

uv venv agenticRAG --python 3.12
uv pip install -r requirements.txt

uv pip install --upgrade pip setuptools wheel

streamlit run app.py

# remove all instaalrtion
pip freeze > to_remove.txt && pip uninstall -r to_remove.txt -y


####install uv
# Open Windows Power Shell and Run the below command
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# Using winget
winget install --id=astral-sh.uv  -e

# Using scoop
scoop install main/uv


