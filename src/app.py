import gradio as gr
import pandas as pd
from sklearn.preprocessing import normalize
from sklearn.neighbors import NearestNeighbors

# 1. Preparando o motor de recomendação
df = pd.read_csv('data/user_data.csv')
df_grouped = df.groupby(['user_id', 'song_id'])['play_count'].sum().reset_index()
user_item_matrix = df_grouped.pivot(index='user_id', columns='song_id', values='play_count').fillna(0)

item_user_matrix = user_item_matrix.T
item_user_norm = normalize(item_user_matrix, norm='l2', axis=1)
item_user_norm_df = pd.DataFrame(item_user_norm, index=item_user_matrix.index, columns=item_user_matrix.columns)

knn = NearestNeighbors(metric='cosine', algorithm='brute')
knn.fit(item_user_norm_df)

# 2. A função que a interface vai chamar
def recomendar(user_id_str):
    try:
        user_id = int(user_id_str)
        if user_id not in user_item_matrix.index:
            return f"Usuário {user_id} não encontrado na base de dados."
        
        user_history = user_item_matrix.loc[user_id]
        musicas_ouvidas = user_history[user_history > 0].index.tolist()
        
        recomendacoes = {}
        for song_id in musicas_ouvidas:
            dist, indices = knn.kneighbors([item_user_norm_df.loc[song_id]], n_neighbors=4)
            for i in range(1, len(dist[0])):
                sim_song = item_user_norm_df.index[indices[0][i]]
                if sim_song not in musicas_ouvidas:
                    recomendacoes[sim_song] = recomendacoes.get(sim_song, 0) + (1 - dist[0][i])
        
        rec_ordenadas = sorted(recomendacoes.items(), key=lambda x: x[1], reverse=True)
        top_3 = [str(s) for s, score in rec_ordenadas[:3]]
        
        if not top_3:
            return "Não há dados suficientes para novas recomendações."
            
        return f"Recomendamos as músicas: {', '.join(top_3)}"
        
    except ValueError:
        return "Por favor, digite um número válido para o ID do usuário."

# 3. Construindo a Interface Visual com Gradio
interface = gr.Interface(
    fn=recomendar,
    inputs=gr.Textbox(label="Digite o ID do Usuário (ex: 1, 2 ou 3)"),
    outputs=gr.Textbox(label="Músicas Recomendadas pela IA"),
    title="🎧 Playcatch - Sistema de Recomendação",
    description="Descubra novas músicas com base no seu histórico de reprodução. Nossa IA analisa o comportamento de perfis similares para sugerir seus próximos hits!",
    theme="huggingface"
)

# Liga o servidor do aplicativo
if __name__ == "__main__":
    interface.launch(inbrowser=True)