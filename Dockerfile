FROM mcr.microsoft.com/azureml/openmpi4.1.0-ubuntu22.04:latest

RUN pip install -r requirements.txt

ENV MODEL_DIR=./model/INPUT_model_path 

COPY ./model/got-persona-cls/ ./model/
COPY app.py .

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]