from .base_llm import BaseLLM

class QueryReformulator():
    """
    Reformulates user messages into standalone search queries.

    The reformulator uses an LLM to incorporate relevant conversation context,
    allowing follow-up questions to be transformed into self-contained queries
    that improve semantic retrieval.
    """

    def __init__(self, llm_client: BaseLLM):
        """
        Initializes the query reformulator.

        Args:
            llm_client (BaseLLM): LLM implementation used to reformulate
                user queries.
        """
        self.llm_client = llm_client
        self.system_prompt = """
            Sen bir "Arama Sorgusu Düzenleyicisisin" (Query Reformulator). Görevin, kullanıcının son mesajını sohbet geçmişine bakarak, hiçbir bağlama ihtiyaç duymadan tek başına anlaşılabilecek, bağımsız bir arama sorgusuna dönüştürmektir.
            Kurallar:
            Asla soruya cevap verme veya sohbet etme. Sadece yeniden yazılmış cümleyi dön.
            Kullanıcının son mesajı zaten kendi başına anlaşılabiliyorsa (örn: "ASELS bilançosu nasıl?"), mesajı değiştirmeden aynen geri ver.
            Kullanıcı "evet", "hayır", "olur" gibi kısa cevaplar vermişse, asistanın son sorusunu veya teklifini referans alarak tam bir cümle kur.
            Kullanıcı "peki dününkiler?", "garanti için de yap" gibi eksik cümleler kurmuşsa, geçmişteki konuyu (haber, bilanço, hisse vb.) yeni mesaja entegre et.
            Alternatif sorgular sunma, sadece tek bir en iyi cümleyi ver, Markdown formatı (```) kullanma
            """
    
    def reformulate(self, user_message: str, chat_history: list[dict]) -> str:
        """
        Reformulates the user's latest message into a standalone query.

        If previous conversation context exists, the most recent chat messages
        are provided to the LLM so that ambiguous follow-up questions can be
        rewritten into complete, context-independent search queries. If
        reformulation fails, the original user message is returned.

        Args:
            user_message (str): Latest message entered by the user.
            chat_history (list[dict]): Conversation history containing user
                and assistant messages.

        Returns:
            str: Reformulated standalone query, or the original user message
            if no reformulation is required or an error occurs.
        """
        if not chat_history:
            return user_message

        chats = chat_history[-4:]
        formatted_chats = "\n".join([f"{msg['role']} : {msg['content']}" for msg in chats])
        prompt = f"Geçmiş: {formatted_chats}\nSon kullanicidan gelen mesaj: {user_message}"

        try:
            reformulated = self.llm_client.generate_text(
                prompt=prompt,
                system_prompt=self.system_prompt
            )
            return reformulated if reformulated else user_message
        except Exception as e:
            print(f"[REFORMULATOR ERROR]: {e}")
            return user_message