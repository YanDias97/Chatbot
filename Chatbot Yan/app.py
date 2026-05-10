from flask import Flask, render_template, request, jsonify
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd
import json
import random
import os

app = Flask(__name__)

# ======================================================
# 1. CARREGAMENTO E TREINAMENTO DA IA
# ======================================================
def treinar_modelo():
    try:
        # Carrega os dados
        dados = pd.read_csv("perguntas.csv", encoding='utf-8')
        frases = dados["frase"].astype(str).tolist()
        categorias = dados["categoria"].astype(str).tolist()

        # Treina a inteligência
        vetorizador = CountVectorizer(strip_accents='unicode', lowercase=True)
        x = vetorizador.fit_transform(frases)
        modelo = MultinomialNB()
        modelo.fit(x, categorias)

        # Carrega as respostas
        with open("respostas.json", "r", encoding="utf-8") as f:
            respostas_banco = json.load(f)
            
        return vetorizador, modelo, respostas_banco
    except Exception as e:
        print(f"❌ ERRO AO INICIAR: {e}")
        return None, None, None

# Inicializa a IA uma única vez ao abrir o servidor
vetorizador, modelo, respostas_banco = treinar_modelo()

# ======================================================
# 2. ROTAS DO SITE
# ======================================================

# Rota para abrir a página inicial (o index.html)
@app.route("/")
def home():
    return render_template("index.html")

# Rota que o site usa para "conversar" com o Python
@app.route("/perguntar", methods=["POST"])
def perguntar():
    if not modelo:
        return jsonify({"resposta": "Erro: Modelo não carregado."})

    # Pega o que o usuário digitou no site
    # (Altere para request.json.get("texto") se seu JS enviar via JSON)
    texto_usuario = request.form.get("texto")
    
    if not texto_usuario:
        return jsonify({"resposta": "Por favor, digite algo!"})
        
    texto_usuario = texto_usuario.lower().strip()

    # A IA processa a pergunta
    vetor_input = vetorizador.transform([texto_usuario])
    
    # Calcula a probabilidade
    probs = modelo.predict_proba(vetor_input)[0]
    confianca = max(probs)
    categoria_prevista = modelo.predict(vetor_input)[0]

    # Escolhe a resposta (confiança mínima de 20%)
    if confianca < 0.20:
        resposta_final = "Yan 🤖: Desculpe, não entendi sua dúvida. Pode reformular?"
    else:
        opcoes = respostas_banco.get(categoria_prevista, ["Estou processando sua solicitação..."])
        resposta_final = random.choice(opcoes)

    # Devolve a resposta para o site
    return jsonify({"resposta": resposta_final})

# ======================================================
# 3. EXECUÇÃO DO SERVIDOR
# ======================================================
if __name__ == "__main__":
    print("\n" + "="*50)
    print("SERVIDOR INICIADO COM SUCESSO!")
    print("Acesse no navegador: http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True)