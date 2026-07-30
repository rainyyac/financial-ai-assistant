"""
Command-line interface for testing the financial assistant.

This script starts an interactive terminal session where users can submit
financial questions, receive AI-generated responses, and inspect any
runtime errors during development.
"""

from src.services.assistant import FinancialAssistant
import traceback

if __name__ == "__main__":
    print("===============================================")
    print("TCMB Veri Platformu - AI Asistan Test Terminali")
    print("===============================================")
    
    while True:
        user_input = input("\nSoru: ")
        
        if user_input.lower() in ['q', 'quit', 'exit']:
            print("Kapatılıyor...")
            break
            
        if not user_input.strip():
            continue
            
        try:
            assistant = FinancialAssistant()
            result = assistant.ask(user_input)
            
            print(f"\nAsistan: {result}\n")
            print("-" * 50)
            
        except Exception as e:
            print(f"\n[ERROR] Bir hata oluştu: {e}")
            traceback.print_exc()