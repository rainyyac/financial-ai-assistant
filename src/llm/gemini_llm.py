import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from .base_llm import BaseLLM
 

load_dotenv()
ROOT_DIR = "../data/APIs"

class GeminiLLM(BaseLLM):
    """
    Gemini implementation of the LLM interface.

    This class uses Google's Gemini API with function calling to select
    financial API endpoints, analyze API responses, and perform general
    text generation tasks.
    """

    def __init__(self):
        """
        Initializes the Gemini client using the API key from the environment.
        """
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.default_language = os.getenv("DEFAULT_LANGUAGE")

    def select_api(self, user_query, top_k_apis):
        """
        Uses Gemini's function calling capability to select the most appropriate
        API endpoint for the user's request.

        Candidate APIs are converted into Gemini function declarations and
        provided as tools. If Gemini chooses a function, the selected endpoint
        and extracted parameters are returned.

        Args:
            user_query (str): User's natural language query.
            top_k_apis (list): Candidate APIs retrieved through semantic search.

        Returns:
            dict: Selected endpoint, extracted parameters, and the model's
            response. If no suitable endpoint is selected, the endpoint and
            parameters are returned as ``None``.
        """
        print(f"Connected to Gemini, sending the top_k_apis {top_k_apis}")
        gemini_tools = self._format_tools_for_gemini(top_k_apis)
        
        sys_instruct = f"""You are a senior financial assistant. Use the provided tools to answer the user's questions. Summarize the data clearly and comprehensibly.

        LANGUAGE & TONE RULE:
        1. Always detect the language of the user's input query. If your task requires generating text for parameters or responses, use the EXACT same language.
        2. If the query language is ambiguous, fall back to the default system language: {self.default_language}.
        3. Maintain a professional, objective, and helpful financial tone."""

        self.chat = self.client.chats.create(
            model="gemini-3.5-flash",
            config=types.GenerateContentConfig(
                tools=gemini_tools,
                temperature=0.1,
                system_instruction=sys_instruct
            )
        )
        
        try:
            response = self.chat.send_message(user_query)
        except Exception as e:
            print(f"[ERROR] Gemini select_api error: {e}")
            return {
                "endpoint": None,
                "parameters": None,
                "response": "Gemini is currently unavailable. Please try again in a few moments."
            }

        if response.function_calls:
            for function_call in response.function_calls:
                called_function = function_call.name
                args = function_call.args

                original_endpoint = called_function.replace("_", "/")
                
                return {
                    "endpoint": original_endpoint,
                    "parameters": args,
                    "response": response.text
                }
        else:
            return {
                    "endpoint": None,
                    "parameters": None,
                    "response": response.text
                }

    def analyze_response(self, user_query, endpoint, api_data):
        """
        Generates a natural language explanation of the API response.

        The retrieved API data is sent back to Gemini as a function response,
        allowing the model to produce a concise, user-friendly answer.

        Args:
            user_query (str): Original user request.
            endpoint (str): Executed API endpoint.
            api_data (dict): JSON data returned by the API.

        Returns:
            str: Gemini's natural language analysis of the API response.
        """
        print("Gemini received data, analyzing for final response (Streaming)...")
                        
        response_stream = self.chat.send_message_stream(
            types.Part.from_function_response(
                name=endpoint.replace("/", "_"),
                response={"result": api_data}
            )
        )
        for chunk in response_stream:
            if chunk.text:
                yield chunk.text

    def generate_text(self, prompt, system_prompt):
        """
        Generates text using Gemini without invoking function calling.

        This helper method is intended for standalone text generation tasks,
        such as query reformulation or other utility prompts.

        Args:
            prompt (str): User prompt.
            system_prompt (str): System instructions for the model.

        Returns:
            str: Generated text or an error message if generation fails.
        """
        try:
            response_stream = self.client.models.generate_content_stream(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1
                )
            )
            return "".join([chunk.text for chunk in response_stream if chunk.text])
            
        except Exception as e:
            print(f"Gemini generate_text error: {e}")
            return "There has been a problem when generating text."

    def _format_tools_for_gemini(self, top_k_apis):
        """
        Converts API definitions into Gemini function declarations.

        Args:
            top_k_apis (list): Candidate API definitions.

        Returns:
            list: List of Gemini Tool objects containing function declarations.
        """
        declarations = []

        for api in top_k_apis:
            raw_json = api["raw_json"]
            endpoint = raw_json.get("endpoint")
            function_name = endpoint.replace("/", "_")
            properties = {}
            required_fields = []

            for param in raw_json.get("parameters", []):
                param_name = param["name"]
                properties[param_name] = self._type_mapper(param)
                if param.get("required"):
                    required_fields.append(param_name)

            decl = types.FunctionDeclaration(
                name=function_name,
                description=raw_json.get("description"),
                parameters={
                    "type": "OBJECT",
                    "properties": properties,
                    "required": required_fields
                }
            )
            declarations.append(decl)
            
        return [types.Tool(function_declarations=declarations)]    


    def _type_mapper(self, param):
        """
        Maps an API parameter definition to Gemini's property schema.

        Args:
            param (dict): Parameter definition from the API specification.

        Returns:
            dict: Gemini-compatible property definition.
        """
        gemini_property = {"description": param.get("description", "")}
        raw_type = param.get("type", "string").lower()
        
        if raw_type in ["integer", "int"]:
            gemini_property["type"] = "INTEGER"
        elif raw_type in ["float", "double", "number"]:
            gemini_property["type"] = "NUMBER"
        elif raw_type in ["boolean", "bool"]:
            gemini_property["type"] = "BOOLEAN"
        elif raw_type == "enum":
            gemini_property["type"] = "STRING"
            if "values" in param:
                gemini_property["enum"] = list(param["values"].keys())
        elif "array" in raw_type or "list" in raw_type:
            gemini_property["type"] = "ARRAY"
            gemini_property["items"] = {"type": "STRING"}
        else:
            gemini_property["type"] = "STRING"

        return gemini_property