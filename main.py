import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langdetect import detect, DetectorFactory

# Assurer des résultats reproductibles
DetectorFactory.seed = 0


# --------------------------------------------------
# 1. CONFIGURATION DE LA PAGE
# --------------------------------------------------

st.set_page_config(
    page_title="SmartPlag",
    page_icon="🔍",
    layout="wide"
)


# --------------------------------------------------
# 2. INTERFACE PRINCIPALE
# --------------------------------------------------

st.title("🔍 SmartPlag")

st.subheader(
    "Système intelligent de détection de similarité textuelle"
)

st.write(
    "Comparez deux documents pour identifier leurs ressemblances."
)


# --------------------------------------------------
# 3. ACQUISITION DU CONTEXTE DOCUMENTAIRE
# --------------------------------------------------

st.markdown("### ⚙️ Contexte du document")

document_type = st.selectbox(
    "Quel est le type de document à analyser ?",
    [
        "Rapport académique",
        "Article scientifique",
        "Texte général"
    ]
)

st.caption(
    "SmartPlag utilisera ce contexte pour adapter son analyse."
)


# --------------------------------------------------
# 4. SAISIE DES DOCUMENTS
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 📄 Document 1")

    text1 = st.text_area(
        "Saisir le premier texte",
        height=250,
        key="text1"
    )

    file1 = st.file_uploader(
        "Ou importer un fichier TXT",
        type=["txt"],
        key="file1"
    )

with col2:
    st.markdown("### 📄 Document 2")

    text2 = st.text_area(
        "Saisir le deuxième texte",
        height=250,
        key="text2"
    )

    file2 = st.file_uploader(
        "Ou importer un fichier TXT",
        type=["txt"],
        key="file2"
    )


# --------------------------------------------------
# 5. RÉCUPÉRATION DES FICHIERS
# --------------------------------------------------

if file1:
    text1 = file1.getvalue().decode(
        "utf-8",
        errors="replace"
    )

if file2:
    text2 = file2.getvalue().decode(
        "utf-8",
        errors="replace"
    )


# --------------------------------------------------
# 6. DÉTECTION AUTOMATIQUE DE LA LANGUE
# --------------------------------------------------

def detect_language(text):

    if len(text.split()) < 10:
        return "Texte trop court"

    try:
        language = detect(text)

        if language == "fr":
            return "Français"

        elif language == "en":
            return "Anglais"

        else:
            return "Autre langue"

    except Exception:
        return "Langue non détectée"


# Détection pour chaque document

if text1.strip():
    language1 = detect_language(text1)
else:
    language1 = "Non disponible"

if text2.strip():
    language2 = detect_language(text2)
else:
    language2 = "Non disponible"


# --------------------------------------------------
# 7. AFFICHAGE DU CONTEXTE LINGUISTIQUE
# --------------------------------------------------

st.markdown("### 🌍 Informations contextuelles")

col_lang1, col_lang2 = st.columns(2)

with col_lang1:
    st.info(f"Document 1 : {language1}")

with col_lang2:
    st.info(f"Document 2 : {language2}")


# --------------------------------------------------
# 8. ANALYSE DES DOCUMENTS
# --------------------------------------------------

if st.button("🔎 Analyser les documents", type="primary"):

    if not text1.strip() or not text2.strip():

        st.warning("Veuillez fournir les deux documents.")

    else:

        # ------------------------------------------
        # 8.1 Adaptation de TF-IDF selon la langue
        # ------------------------------------------

        stop_words = None

        if language1 == "Français" and language2 == "Français":

            stop_words = [
                "le", "la", "les", "un", "une", "des",
                "du", "de", "et", "ou", "en", "dans",
                "pour", "par", "sur", "avec", "est",
                "sont", "ce", "ces", "qui", "que",
                "au", "aux", "son", "sa", "ses",
                "à"
            ]

        elif language1 == "Anglais" and language2 == "Anglais":

            stop_words = "english"

        # ------------------------------------------
        # 8.2 Vectorisation TF-IDF
        # ------------------------------------------

        try:

            vectorizer = TfidfVectorizer(
                stop_words=stop_words
            )

            matrix = vectorizer.fit_transform(
                [text1, text2]
            )

        except ValueError:

            # Si le vocabulaire est vide après le
            # prétraitement, réessayer sans stop words.

            st.warning(
                "Le prétraitement a supprimé tous les termes "
                "exploitables. Une analyse sans suppression "
                "des mots vides sera effectuée."
            )

            try:

                vectorizer = TfidfVectorizer()

                matrix = vectorizer.fit_transform(
                    [text1, text2]
                )

            except ValueError as e:

                st.error(
                    f"Impossible d'analyser les documents : {e}"
                )

                st.stop()

        # ------------------------------------------
        # 8.3 Calcul de la similarité cosinus
        # ------------------------------------------

        if matrix.shape[1] == 0:

            st.warning(
                "Aucun terme exploitable dans les documents."
            )

        else:

            similarity = cosine_similarity(
                matrix[0:1],
                matrix[1:2]
            )[0][0]

            percentage = similarity * 100

            # --------------------------------------
            # 8.4 Affichage des résultats
            # --------------------------------------

            st.divider()

            st.header("📊 Résultats de l'analyse")

            st.metric(
                "Similarité globale",
                f"{percentage:.2f} %"
            )

            if percentage >= 70:

                st.error(
                    "Similarité élevée : documents très proches."
                )

            elif percentage >= 40:

                st.warning(
                    "Similarité modérée : des ressemblances existent."
                )

            else:

                st.success(
                    "Similarité faible : les documents sont "
                    "relativement différents."
                )

            st.progress(float(similarity))

            st.info(
                "Cette mesure repose sur la similarité cosinus "
                "appliquée aux représentations TF-IDF."
            )
