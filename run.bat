@echo off

REM VoiceAgent Run Script for Windows
echo 🚀 Starting VoiceAgent...

REM Activate virtual environment
call venv\Scripts\activate

REM Run the Streamlit app
streamlit run app.py

pause