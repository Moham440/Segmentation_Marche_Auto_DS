import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# --- 0. CONFIGURATION ET FONCTIONS ---

st.set_page_config(
    page_title="Projet Master DS : Aide à l'Achat Auto - Tableau de Bord Interactif",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_data
def load_and_model_data(file_path, n_clusters=4):
    """Charge les données, applique la modélisation et retourne tous les résultats."""
    df = pd.read_csv(file_path)
    numerical_features = ['Prix (DZD)', 'Année', 'Kilométrage (km)', 'Année annonce',
                          'ABS', 'Airbags', 'Bluetooth', 'Clim', 'Caméra arrière', 'GPS', 'Vitres électriques']

    df_processed = df.dropna(subset=numerical_features).copy()
    X_num = df_processed[numerical_features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    pca_full = PCA()
    pca_full.fit(X_scaled)

    pca_2d = PCA(n_components=2)
    principal_components = pca_2d.fit_transform(X_scaled)

    pca_df = pd.DataFrame(data = principal_components, columns = ['PC 1', 'PC 2'])

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init='auto')
    clusters = kmeans.fit_predict(principal_components)

    df_processed['Cluster'] = clusters
    pca_df['Cluster'] = clusters

    loadings = pd.DataFrame(pca_2d.components_.T,
                            columns=['PC 1', 'PC 2'],
                            index=numerical_features)

    return df_processed, pca_df, loadings, pca_2d, pca_full

def plot_correlation_circle(loadings_df, pca_model):
    """Crée le Cercle de Corrélation."""
    loadings_df.index.name = 'Variable'
    loadings_df = loadings_df.reset_index()
    pc1_var = pca_model.explained_variance_ratio_[0] * 100
    pc2_var = pca_model.explained_variance_ratio_[1] * 100

    fig = px.scatter(
        loadings_df, x='PC 1', y='PC 2', text='Variable',
        title="Cercle de Corrélation des Variables",
        labels={'PC 1': f'PC 1 ({pc1_var:.2f}%)', 'PC 2': f'PC 2 ({pc2_var:.2f}%)'},
        color=np.sqrt(loadings_df['PC 1']**2 + loadings_df['PC 2']**2),
        color_continuous_scale=px.colors.sequential.Viridis
    )

    for i in range(len(loadings_df)):
        fig.add_annotation(
            x=loadings_df['PC 1'][i], y=loadings_df['PC 2'][i], ax=0, ay=0,
            showarrow=True, arrowhead=2, arrowsize=1.5, arrowwidth=1, arrowcolor='gray'
        )
    t = np.linspace(0, 2 * np.pi, 100)
    fig.add_scatter(x=np.cos(t), y=np.sin(t), mode='lines', line=dict(color='lightgray', width=1), name='Cercle Unitaire', hoverinfo='none')

    fig.update_layout(height=600, width=600, xaxis=dict(range=[-1.1, 1.1], scaleanchor="y", scaleratio=1),
                      yaxis=dict(range=[-1.1, 1.1]), plot_bgcolor='white')
    fig.update_traces(marker=dict(size=10, opacity=0.8), mode='markers+text', textposition='top center')
    return fig


# --- 3. EXÉCUTION DU MODÈLE ET PRÉPARATION DES DONNÉES ---
DATA_FILE = 'dataset_nettoye.csv'
optimal_k = 4

df_results, pca_df, loadings, pca_2d, pca_full = load_and_model_data(DATA_FILE, optimal_k)

if df_results is None:
    st.stop()

# Définition des noms d'axes pour la clarté dans les titres
PC1_NAME = "Récence / Sécurité"
PC2_NAME = "Équipement Moderne / Usure"

# --- 4. MISE EN PAGE DU DASHBOARD (SIDEBAR & TABS) ---
st.title("🚗 Tableau de Bord Professionnel : Segmentation Auto")

# SIDEBAR pour les filtres globaux
st.sidebar.title("🛠️ Outils & Filtres")
st.sidebar.markdown("---")

# Filtre de Cluster
profils = {0: "Vieux, Faible Kilo", 1: "Usure Intensive", 2: "Meilleur Rapport Q/P", 3: "Haut de Gamme Ancien"}
cluster_options_map = {f"Cluster {k} ({profils[k]})": k for k in sorted(df_results['Cluster'].unique())}
cluster_options_map["Toutes les voitures"] = None

selected_cluster_label = st.sidebar.selectbox(
    "1. Sélectionner un Segment Cible:",
    list(cluster_options_map.keys())
)
selected_cluster = cluster_options_map[selected_cluster_label]

st.sidebar.markdown("---")
st.sidebar.subheader("2. Paramètres d'Affichage")
plot_type = st.sidebar.radio("Type de visualisation (EDA) :", ['Prix', 'Kilométrage', 'Année'])

# Définition des tabs
tab_accueil, tab_eda, tab_modele, tab_reco = st.tabs([
    "🏠 Accueil & KPIs",
    "📈 EDA Détaillée",
    "⚛️ ACP & K-Means",
    "🏆 Recommandations Stratégiques"
])

# ==============================================================================
# TAB 1: ACCUEIL & KPIs
# ==============================================================================
with tab_accueil:
    st.header("Analyse Globale du Marché (1457 Annonces)")

    # KPIs
    col1, col2, col3 = st.columns(3)
    col1.metric(label="Prix Moyen du Marché", value=f"{df_results['Prix (DZD)'].mean()/1_000_000:.2f} M DZD")
    col2.metric(label="Kilométrage Moyen", value=f"{df_results['Kilométrage (km)'].mean():,.0f} km".replace(",", " "))
    col3.metric(label="Année Moyenne", value=f"{df_results['Année'].mean():.1f}")

    st.markdown("---")

    # Distribution par Wilaya et État
    col_wilaya, col_etat = st.columns(2)

    with col_wilaya:
        st.subheader("Distribution des Annonces par Wilaya")
        # Top 10 Wilayas
        top_wilayas = df_results['Wilaya'].value_counts().nlargest(10).reset_index()
        fig_wilaya = px.bar(top_wilayas, x='Wilaya', y='count',
                            title="Top 10 des Wilayas (Volume d'Annonces)",
                            color_discrete_sequence=['#4c78a8'])
        st.plotly_chart(fig_wilaya, use_container_width=True)

    with col_etat:
        st.subheader("Distribution par État du Véhicule")
        fig_etat = px.pie(df_results, names='État',
                         title="Pourcentage par État du Véhicule",
                         hole=.3)
        st.plotly_chart(fig_etat, use_container_width=True)

# ==============================================================================
# TAB 2: EDA DÉTAILLÉE
# ==============================================================================
with tab_eda:
    st.header("Exploration Détaillée des Variables")

    st.subheader(f"Distribution de la Variable : {plot_type}")

    if plot_type == 'Prix':
        fig_dist = px.histogram(df_results, x='Prix (DZD)', nbins=50, title="Fréquence des Prix")
    elif plot_type == 'Kilométrage':
        fig_dist = px.histogram(df_results, x='Kilométrage (km)', nbins=50, title="Fréquence du Kilométrage")
    else: # Année
        fig_dist = px.histogram(df_results, x='Année', nbins=20, title="Fréquence par Année de Fabrication")

    st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Comparaison Prix vs. Kilométrage par État")
    fig_scatter_kilo_prix = px.scatter(df_results, x='Kilométrage (km)', y='Prix (DZD)',
                                        color='État',
                                        hover_data=['Marque', 'Modèle', 'Année'],
                                        title="Impact de l'État sur la Relation Prix/Kilométrage")
    st.plotly_chart(fig_scatter_kilo_prix, use_container_width=True)


# ==============================================================================
# TAB 3: ACP & K-MEANS
# ==============================================================================
with tab_modele:
    st.header("Modélisation : Synthèse des 11 Variables")

    # Cercle de Corrélation et Variance
    col_cercle, col_variance = st.columns(2)

    with col_cercle:
        st.subheader("Cercle de Corrélation")
        fig_circle = plot_correlation_circle(loadings.copy(), pca_2d)
        st.plotly_chart(fig_circle, use_container_width=True)
        st.caption(f"PC 1 = {PC1_NAME} | PC 2 = {PC2_NAME}")

    with col_variance:
        st.subheader("Analyse de la Variance")
        variance_df = pd.DataFrame({'Composante': range(1, len(pca_full.explained_variance_ratio_) + 1),
                                    'Variance Cumulée': pca_full.explained_variance_ratio_.cumsum()})
        fig_scree = px.line(variance_df, x='Composante', y='Variance Cumulée', markers=True,
                            title="Variance Expliquée Cumulée")
        st.plotly_chart(fig_scree, use_container_width=True)
        st.caption("10 composantes expliquent ~90% de la variance totale.")

    # Visualisation des Clusters
    st.subheader(f"Projection des {optimal_k} Clusters")
    pc1_var = pca_2d.explained_variance_ratio_[0] * 100
    pc2_var = pca_2d.explained_variance_ratio_[1] * 100

    fig_clusters = px.scatter(
        pca_df, x='PC 1', y='PC 2', color=pca_df['Cluster'].astype(str),
        hover_data={'Cluster': True, 'PC 1': ':.2f', 'PC 2': ':.2f'},
        title=f"Projection des Voitures (Clusters K={optimal_k})",
        labels={
            'PC 1': f'PC 1 ({pc1_var:.2f}%) - {PC1_NAME}',
            'PC 2': f'PC 2 ({pc2_var:.2f}%) - {PC2_NAME}'
        }
    )
    st.plotly_chart(fig_clusters, use_container_width=True)


# ==============================================================================
# TAB 4: RECOMMANDATIONS STRATÉGIQUES
# ==============================================================================
with tab_reco:
    st.header("Synthèse Décisionnelle et Comparaison des Segments")

    summary = df_results.groupby('Cluster').agg(
        Count=('Prix (DZD)', 'count'),
        Prix_Moyen=('Prix (DZD)', 'mean'),
        Annee_Moyenne=('Année', 'mean'),
        Kilo_Moyen=('Kilométrage (km)', 'mean')
    ).reset_index()

    # 4.1 COMPARAISON GRAPHIQUE DES MÉTRIQUES CLÉS
    st.subheader("Comparaison Croisée des Clusters")

    col_comp_prix, col_comp_annee = st.columns(2)

    with col_comp_prix:
        # Comparaison Prix
        fig_comp_prix = px.bar(summary, x='Cluster', y='Prix_Moyen', color='Cluster',
                               title="Prix Moyen par Cluster (DZD)",
                               text=summary['Prix_Moyen'].apply(lambda x: f'{x/1e6:.2f} M'))
        st.plotly_chart(fig_comp_prix, use_container_width=True)
        st.caption("Le Cluster 2 présente le prix le plus bas.")

    with col_comp_annee:
        # Comparaison Année et Kilo
        fig_comp_annee = px.bar(summary, x='Cluster', y='Annee_Moyenne', color='Cluster',
                                title="Année Moyenne par Cluster",
                                text='Annee_Moyenne')
        st.plotly_chart(fig_comp_annee, use_container_width=True)
        st.caption("Le Cluster 2 est l'un des plus récents (avec Cluster 1).")

    # 4.2 RECOMMANDATION
    st.subheader("🎯 Tendre vers le Cluster 2 : Le Meilleur Compromis")
    st.success("""
    **STRATÉGIE OPTIMALE :** Concentrer les recherches sur le **Cluster 2 (Meilleur Rapport Qualité/Prix)**.
    * **Justification :** Il combine la **deuxième meilleure récence** (Année moyenne 2017) avec le **prix le plus bas du marché** (2.86 M DZD).
    * **Conclusion :** L'acheteur obtient un véhicule moderne et fonctionnel sans payer la prime de luxe ou l'usure excessive.
    """)


    # 4.3 EXPLORATION DÉTAILLÉE (avec filtre de la Sidebar)
    st.markdown("---")

    if selected_cluster is not None:
        cluster_data_filtered = df_results[df_results['Cluster'] == selected_cluster].copy()

        st.subheader(f"Détail des Annonces du Cluster {selected_cluster} ({profils[selected_cluster]})")

        # Afficher la distribution des Marques dans ce cluster
        fig_marque = px.bar(cluster_data_filtered['Marque'].value_counts().nlargest(10).reset_index(),
                            x='Marque', y='count',
                            title=f"Top 10 des Marques dans le Cluster {selected_cluster}")
        st.plotly_chart(fig_marque, use_container_width=True)

        # Affichage du tableau de données filtrées
        cluster_data_filtered['Prix (M DZD)'] = (cluster_data_filtered['Prix (DZD)'] / 1_000_000).round(2)
        st.dataframe(cluster_data_filtered[['Marque', 'Modèle', 'Prix (M DZD)', 'Année', 'Kilométrage (km)', 'Wilaya', 'État', 'Extras']].head(50),
                     use_container_width=True)
    else:
        st.info("Utilisez la barre latérale pour sélectionner un segment et voir la répartition des marques et les annonces détaillées.")