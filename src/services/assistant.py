import os
from src.llm.factory import get_llm
from src.core.preprocessing import fetch_data
from src.core.similarity_search import find_best_matching_apis
from src.llm.reformulator import QueryReformulator

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__)) # .../src/services
SRC_DIR = os.path.dirname(CURRENT_DIR)                   # .../src
PROJECT_ROOT = os.path.dirname(SRC_DIR)                  # .../mini-chatbot

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
DB_PATH = os.path.join(DATA_DIR, "api_vector_db.pkl")

class FinancialAssistant:
    """
    Main service class coordinating the financial assistant workflow.

    It combines query reformulation, semantic API retrieval, API selection,
    data fetching, and response generation into a single end-to-end pipeline.
    """

    def __init__(self):
        """
        Initializes the financial assistant.

        Creates the configured LLM implementation and the query reformulation
        service used to improve semantic API retrieval.
        """
        self.llm = get_llm()
        self.reformulator = QueryReformulator(self.llm)

    def ask(self, user_query, chat_history=None):
        """
        Processes a user's financial question and returns a natural language answer.

        Args:
            user_query (str): User's financial question.
            chat_history (list[dict], optional): Previous conversation messages
                used for query reformulation. Defaults to ``None``.

        Returns:
            str: Natural language response generated from the retrieved API data.
        """

        if not os.path.exists(DB_PATH):
            print("Veri tabanı bulunamadı, oluşturuluyor...")
            import src.core.embedding as embedding
            embedding.process_all_data_and_save(DATA_DIR, DB_PATH)
        else:
            print("Vektör veri tabanı hazır, doğrudan yükleniyor.")

        if chat_history is None:
            chat_history = []
        
        search_query = self.reformulator.reformulate(user_query, chat_history)
        print(f"User Query: {user_query}")
        print(chat_history)
        print(f"Considering history: {search_query}")

        top_4_apis = find_best_matching_apis(search_query, 4)

        selected_apis = self.llm.select_api(user_query, top_4_apis)

        endpoint = selected_apis.get("endpoint")
        args = selected_apis.get("parameters", {})

        if not endpoint or endpoint == "null":
            print("Endpoint bulunamadı...")
            
            fallback_message = (
                "Sorguladığınız konuyla ilgili doğrudan çekilebilecek bir finansal veri kaynağı (API) bulunamadı. "
                "Lütfen sorgunuzu hisse kodu (örn: THYAO), haber, bilanço veya belirli bir gösterge belirterek detaylandırın."
            )
            
            yield fallback_message
            return

        api_data = fetch_data(endpoint, args)

        yield from self.llm.analyze_response(user_query, endpoint, api_data)