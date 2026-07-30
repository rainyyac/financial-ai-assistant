import json
import re
from openai import OpenAI
from .base_llm import BaseLLM

class QwenLLM(BaseLLM):
    """
    Qwen implementation of the LLM interface.

    This class communicates with a locally hosted Qwen model through the
    OpenAI-compatible LM Studio API. It is responsible for selecting API
    endpoints, analyzing API responses, and generating auxiliary text.
    """

    def __init__(self):
        """
        Initializes the client for communicating with the locally hosted
        language model via the LM Studio OpenAI-compatible API.
        """
        self.client = OpenAI(
            base_url = "http://localhost:1234/v1",
            api_key="lm-studio"
        )

    def select_api(self, user_query, top_k_apis):
        """
        Uses the local Qwen model to select the most appropriate API endpoint
        for the user's request.

        A prompt containing the candidate APIs is generated and sent to the
        model. The returned JSON is parsed to determine the selected endpoint
        and its parameters.

        Args:
            user_query (str): User's natural language request.
            top_k_apis (list): Candidate APIs retrieved through semantic search.

        Returns:
            dict: Selected endpoint and extracted parameters. If the response
            cannot be parsed or no endpoint is selected, the endpoint and
            parameters are returned as ``None``.
        """
        selection_prompt = self._build_selection_prompt(user_query, top_k_apis)
        selection_response = self._call_llm(selection_prompt)
            
        print(f"Connected to Qwen")
        parsed_request = self._safe_json_load(selection_response)
            
        if not parsed_request or "endpoint" not in parsed_request:
            print("[ERROR] Qwen geçerli bir JSON formatı veya endpoint döndüremedi.")
            return {
                "endpoint": None,
                "parameters": None,
                "response": "Üzgünüm, bu isteği işleyebilmek için uygun veri kaynağını anlayamadım."
            }
        
        return {
            "endpoint": parsed_request["endpoint"],
            "parameters": parsed_request.get("parameters", {})
        }
            

    def analyze_response(self, user_query, endpoint, data):
        """
        Generates a natural language explanation of the API response.

        The API response is converted into a prompt and analyzed by the local
        language model to produce a concise, user-friendly answer.

        Args:
            user_query (str): Original user request.
            endpoint (str): Executed API endpoint.
            data (dict): JSON response returned by the API.

        Returns:
            str: Natural language analysis of the API response.
        """
        print("Qwen gelen verileri analiz ediyor...")
        analysis_prompt = self._build_analysis_prompt(user_query, data)
        
        final_response = self._call_llm(analysis_prompt)
        return final_response

    def generate_text(self, prompt, system_prompt):
        """
        Generates text using the local language model.

        This helper method is intended for standalone text generation tasks,
        such as query reformulation or utility prompts.

        Args:
            prompt (str): User prompt.
            system_prompt (str): System instructions for the model.

        Returns:
            str: Generated text or an error message if generation fails.
        """
        try:
            return self._call_llm(prompt=prompt, system_message=system_prompt)
            
        except Exception as e:
            print(f"Qwen generate_text hatası: {e}")
            return "Sorgu işlenirken bir hata oluştu."

    def _call_llm(self, prompt, system_message="Sen kıdemli bir finans asistanısın."):
        """
        Sends a prompt to the locally hosted language model.

        Args:
            prompt (str): User prompt.
            system_message (str, optional): System instructions guiding the
                model's behavior.

        Returns:
            str: Model-generated response.
        """
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]
        
        response = self.client.chat.completions.create(
            model="local-model",
            messages=messages,
            temperature=0.1
        )
        
        return response.choices[0].message.content

    def _build_selection_prompt(self, user_query, top_k_apis):
        """
        Constructs the prompt used for API selection.

        Args:
            user_query (str): User's natural language request.
            top_k_apis (list): Candidate APIs retrieved through semantic search.

        Returns:
            str: Prompt used for endpoint selection.
        """
        api_descriptions = ""
        for api in top_k_apis:
            raw = api["raw_json"]
            api_descriptions += f"- Endpoint: {raw.get('endpoint')}\n"
            api_descriptions += f"  Açıklama: {raw.get('description')}\n"
            api_descriptions += f"  Parametreler: {json.dumps(raw.get('parameters', []), ensure_ascii=False)}\n\n"

        prompt = f"""Sen bir finans API uzmanısın.
        
    Kullanıcının sorusu:
    {user_query}

    Kullanabileceğin API'ler:
    {api_descriptions}

    Görevlerin:
    1. Kullanıcının sorusunu yanıtlamak için en uygun endpoint'i seç.
    2. API parametrelerini kullanıcının isteğine göre doldur.
    3. SADECE aşağıdaki formatta geçerli bir JSON döndür. Başka hiçbir açıklama, giriş veya çıkış metni yazma:

    {{
    "endpoint": "SEÇİLEN_ENDPOINT",
    "parameters": {{
        "parametre_adi": "değeri"
    }}
    }}
    """
        return prompt

    def _safe_json_load(self, text):
        """
        Safely extracts and parses a JSON object from the model's response.

        Markdown code fences are removed if present. If direct parsing fails,
        a regular expression is used to locate a JSON object within the text.

        Args:
            text (str): Raw model response.

        Returns:
            dict | None: Parsed JSON object if successful; otherwise ``None``.
        """
        try:
            text = text.strip()

            if text.startswith("```json"):
                text = text[7:]
            if text.startswith("```"):
                text = text[3:]
            if text.endswith("```"):
                text = text[:-3]
                
            return json.loads(text.strip())
        except json.JSONDecodeError:
            print("[WARNING] Doğrudan JSON parse edilemedi, Regex deneniyor...")
            match = re.search(r'\{.*\}', text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError as e:
                    print(f"[ERROR] Regex sonrası JSON hatası: {e}")
            return None

    def _build_analysis_prompt(self, user_query, api_result):
        """
        Builds the prompt used to analyze an API response.

        The API response is serialized to JSON and truncated if necessary to
        keep the prompt within the model's context limits.

        Args:
            user_query (str): Original user request.
            api_result (dict): JSON response returned by the API.

        Returns:
            str: Prompt instructing the model to explain the API response.
        """
        json_str = json.dumps(api_result, ensure_ascii=False, indent=2)
 
        max_chars = 4000
        
        if len(json_str) > max_chars:
            print(f"[WARNING] API verisi çok uzun ({len(json_str)} karakter), model için kırpılıyor...")
            json_str = json_str[:max_chars] + "\n\n... [VERİ ÇOK UZUN OLDUĞU İÇİN BURADA KESİLDİ] ..."

        prompt = f"""Kullanıcı şu soruyu sordu: {user_query}
        API'den gelen yanıt:
        {json_str}

        Bu veriyi analiz et ve kullanıcıya sade, profesyonel, anlaşılır bir Türkçe ile anlat. Gerekirse listeler kullanarak okumayı kolaylaştır."""
        return prompt    