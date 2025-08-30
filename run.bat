python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
echo Now run: streamlit run app\app.py
