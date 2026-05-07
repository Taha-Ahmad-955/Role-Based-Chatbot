Role-Based AI Chatbot using Streamlit + LangChain + Groq

An advanced multi-role AI chatbot built with Streamlit, LangChain, and Groq API.
This project allows users to switch between different AI personalities such as Teacher, Programmer, Doctor, Lawyer, Historian, Psychologist, Friend, and more.

The chatbot dynamically changes its behavior, tone, response style, and reasoning based on the selected role.

Features
Multiple AI assistant roles
Dynamic role switching
Persistent chat history using Streamlit session state
Adjustable model temperature
Groq API integration
LangChain prompt management
Clean and interactive Streamlit UI
Error handling support
Structured system prompting
Available Roles
Default Assistant
Teacher
Programmer
Doctor
Lawyer
Historian
Friend
Geopolitical Discussion Partner
Psychologist

Each role has:

Custom behavior
Specialized tone
Domain-specific instructions
Unique response structure
Technologies Used
Python
Streamlit
LangChain
LangChain Core
LangChain Groq
Groq API
Python Dotenv
Project Structure
project/
│
├── app.py
├── .env
├── requirements.txt
└── README.md
Installation
1. Clone Repository
git clone <your-repository-link>
cd <repository-folder>
2. Create Virtual Environment (Optional but Recommended)
Windows
python -m venv venv
venv\Scripts\activate
Linux/Mac
python3 -m venv venv
source venv/bin/activate
Install Requirements
pip install -r requirements.txt
Requirements

Create a requirements.txt file with:

streamlit
langchain
langchain-core
langchain-groq
python-dotenv
Setup Environment Variables

Create a .env file in the project root:

GROQ_API_KEY=your_api_key_here

Get your Groq API key from:

https://console.groq.com/keys

Run the Application
streamlit run app.py
How It Works
User selects a role from the dropdown menu
A role-specific system prompt is loaded
LangChain creates a structured prompt pipeline
Groq model generates responses based on the selected personality
Chat history is stored using Streamlit session state
Key Concepts Used
Prompt Engineering

Each assistant role is powered by carefully designed system prompts that control:

Tone
Expertise
Teaching style
Safety boundaries
Response structure
Session State

Streamlit session state is used to:

Store chat history
Preserve conversations
Manage role switching
Temperature Control

Users can dynamically control response creativity using the temperature slider.

Example Use Cases
Learning concepts with Teacher mode
Coding help with Programmer mode
Psychology discussions
Legal information guidance
Historical analysis
Friendly life conversations
Geopolitical discussions
Future Improvements
Streaming responses
Voice input/output
Chat export
Memory system
Multiple model support
Authentication system
Database integration
Dark mode UI
RAG integration
File upload support
Disclaimer

This project is for educational and informational purposes only.

Doctor mode does NOT replace medical professionals
Lawyer mode does NOT provide legal advice
Psychological discussions are NOT therapy

Always consult qualified professionals for serious matters.
