import os
import json
import anthropic
from dotenv import load_dotenv
from .base_llm import BaseLLM
from datetime import datetime, timedelta

load_dotenv()

class ClaudeLLM(BaseLLM):
    """
    Claude implementation of the LLM interface using Anthropic's API.

    This class is responsible for selecting the most appropriate API endpoint,
    generating natural language analyses of API responses, and producing
    auxiliary text generations.
    """

    def __init__(self):
        """
        Initializes the Claude client and stores commonly used date values.

        The current date and the previous day's date are precomputed because
        they are frequently required when selecting financial API endpoints.
        """
        self.client = anthropic.Anthropic()
        self.model_name = "claude-sonnet-4-6"
        self.default_language = os.getenv("DEFAULT_LANGUAGE", "tr")
        self.today = datetime.now()
        self.yesterday = self.today - timedelta(days=1)

        self.today_str = self.today.strftime("%Y%m%d")
        self.yesterday_str = self.yesterday.strftime("%Y%m%d")

    def select_api(self, user_query, top_k_apis):
        """
        Uses Claude to select the most appropriate API endpoint for a user query.

        The model receives the user's request together with the candidate APIs
        retrieved through semantic search and returns the selected endpoint and
        its extracted parameters as a JSON object.

        Args:
            user_query (str): User's natural language request.
            top_k_apis (list): Candidate APIs ranked by semantic similarity.

        Returns:
            dict: Selected endpoint and the parameters required to execute it.
        """
        endpoints = []
        scores = []
        for api in top_k_apis:
            endpoints.append(api["endpoint"])
            scores.append(api["score"])

        print(f"Connected to Claude, sending the top_k_apis:")
        print(*endpoints, sep=", ")
        print(*scores, sep=", ")
        print(top_k_apis)

        system_prompt = f"""You are a financial API routing assistant. 
        Select the most appropriate API endpoint for the user's query and return ONLY a valid JSON.

        CRITICAL JSON RULE: 
        DO NOT wrap your response in ```json and ``` tags. Return pure JSON text only.
        Format: {{"endpoint": "Selected/Endpoint", "parameters": {{"param1": "value1"}}}}
        If there is no suitable endpoint, set the endpoint value to null.

        LANGUAGE & TONE RULE:
        1. Always detect the language of the user's input query. If your task requires generating text for parameters, use the EXACT same language (e.g., if the user asks in English, use English; if in Turkish, use Turkish).
        2. If the query language is ambiguous, fall back to the default system language: {self.default_language}.
        3. Note: The strict JSON rule ALWAYS applies, regardless of the language detected.

        IMPORTANT CONTEXT:
        Today's date: {self.today_str}
        Yesterday's date: {self.yesterday_str}"""

        user_prompt = f"User Query: {user_query}\n\nAvailable Endpoints:\n{top_k_apis}"
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ]
        )
        
        response_text = response.content[0].text.strip()
        
        if response_text.startswith("```"):
            response_text = response_text.replace("```json", "").replace("```", "").strip()
            
        print(f"Cleaned JSON Response: {response_text}")
        return json.loads(response_text)

    def analyze_response(self, user_query, endpoint, data):
        """
        Generates a user-friendly explanation of the API response.

        The API response is converted to JSON and truncated if necessary to stay
        within Claude's input limits before being analyzed by the model.

        Args:
            user_query (str): Original user request.
            endpoint (str): API endpoint that was executed.
            data (dict): JSON response returned by the API.

        Returns:
            str: Natural language explanation of the retrieved financial data.
        """

        json_str = json.dumps(data, ensure_ascii=False, indent=2)

        max_chars = 4000
        if len(json_str)>max_chars:
            print(f"[WARNING] API verisi çok uzun ({len(json_str)} karakter), Claude için kırpılıyor...")
            json_str = json_str[:max_chars] + "\n\n... [VERİ ÇOK UZUN OLDUĞU İÇİN BURADA KESİLDİ] ..."

        system_prompt = f"""You are an expert financial assistant. 
        Analyze the provided API data and explain it to the user in a clear, professional, and easy-to-understand manner.

        LANGUAGE & TONE RULE:
        1. Always detect the language of the user's query and respond in the EXACT same language (e.g., if the user asked in English, answer in English; if in Turkish, answer in Turkish; if in German, answer in German).
        2. If the query language is ambiguous, fall back to the default system language: {self.default_language}.
        3. Maintain a professional, objective, and helpful financial tone. Do not make financial recommendations or investment advice."""

        user_prompt = f"""User Query: {user_query}
        Used Endpoint: {endpoint}
        API Response:
        {json_str}

        Based on the provided API data, answer the user's query."""

        try:
            with self.client.messages.stream(
                model=self.model_name,
                max_tokens=2048,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": user_prompt}
                ]
            ) as stream:
                for text in stream.text_stream:
                    yield text
                    
        except Exception as e:
            return f"Yanıt analiz edilirken bir hata oluştu: {str(e)}"

    def generate_text(self, prompt: str, system_prompt: str) -> str:
        """
        Generates text for general-purpose tasks using Claude.

        This helper method is intended for lightweight text generation tasks
        that do not require API selection or response analysis.

        Args:
            prompt (str): User prompt.
            system_prompt (str): System instructions guiding the model.

        Returns:
            str: Generated text, or an empty string if generation fails.
        """
        try:
            response = self.client.messages.create(
                model="claude-haiku-4-5",
                max_tokens=150,
                temperature=0.0,
                system=system_prompt,
                messages=[
                    {"role":"user", "content": prompt}
                ]
            )
            return response.content[0].text
        except Exception as e:
            print(f"[GENERATE TEXT ERROR]: {str(e)}")
            return ""
