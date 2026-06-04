#installing backend dependencies
py -3.11 -m pip install -r requirements_api.txt

#running fastapi backend
py -3.11 -m uvicorn src.app.api:app --reload --host 127.0.0.1 --port 8000
