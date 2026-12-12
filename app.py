
import streamlit as st
import pandas as pd
from datetime import date

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="The Smart Library",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. CUSTOM DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F7F4EC;
    color: #26382F;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3, h4 {
    font-family: Georgia, serif !important;
    color: #234536 !important;
}

p, label {
    color: #46564B;
}

/* HERO BANNER */

.hero-banner {
    background: linear-gradient(120deg, #183C30, #315D46);
    padding: 45px 35px;
    border-radius: 18px;
    color: #FFF9E9;
    margin-bottom: 25px;
    border-bottom: 5px solid #C6A45B;
}

.hero-banner h1 {
    color: #FFF9E9 !important;
    font-size: 42px !important;
}

.hero-banner p {
    color: #E9E1CE !important;
    font-size: 17px;
}

/* SECTION LABEL */

.section-label {
    color: #A18443;
    font-size: 12px;
    font-weight: bold;
    letter-spacing: 3px;
    text-transform: uppercase;
}

/* BUTTONS */

.stButton > button {
    background-color: #315D46;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 10px;
    font-weight: 600;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #B79550;
    color: white;
    transform: translateY(-2px);
}

/* TABS */

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #EAE5D9;
    border-radius: 9px 9px 0 0;
    padding: 12px 18px;
}

/* METRICS */

[data-testid="stMetric"] {
    background-color: #FFFDF7;
    padding: 18px;
    border-radius: 12px;
    border-left: 4px solid #C19A50;
}

/* CARDS */

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFDF7;
    border: 1px solid #E3DCCB;
    border-radius: 14px;
    padding: 12px;
}

/* INPUTS */

.stTextInput input,
.stSelectbox div[data-baseweb="select"] {
    background-color: #FFFDF7;
    border-radius: 8px;
}

/* FORMS */

[data-testid="stForm"] {
    background-color: #EFEADF;
    padding: 20px;
    border: 1px solid #DED4BE;
    border-radius: 15px;
}

/* PROGRESS */

.stProgress > div > div > div {
    background-color: #C19A50;
}

/* FOOTER */

.footer {
    text-align: center;
    padding: 25px;
    color: #718072;
}

hr {
    border-color: #DCD2BD;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOCAL BOOK DATABASE
# ============================================================

# Format:
# Title, Author, Subject, Genre, Level, Pages,
# Language, Description, Tags

raw_books = [

("The Hidden Life of Trees", "Peter Wohlleben", "Biology", "Nature", "Intermediate", 272, "English",
"Discover how trees communicate and interact with their surroundings.",
"biology plants forests environment ecology nature"),

("The Selfish Gene", "Richard Dawkins", "Biology", "Science", "Advanced", 360, "English",
"Explore evolution and the fascinating role of genes.",
"biology genetics evolution genes science"),

("A Brief History of Time", "Stephen Hawking", "Physics", "Science", "Advanced", 256, "English",
"An exploration of the universe, black holes and time.",
"physics astronomy space universe science"),

("The Code Book", "Simon Singh", "Computer Science", "Technology", "Intermediate", 416, "English",
"Discover the history and science of secret codes.",
"computer science mathematics coding cryptography technology"),

("Wings of Fire", "A. P. J. Abdul Kalam", "Science", "Biography", "Beginner", 180, "English",
"The inspiring autobiography of India's former President.",
"science technology inspiration biography india aerospace"),

("The Discovery of India", "Jawaharlal Nehru", "History", "History", "Advanced", 600, "English",
"Explore India's history, culture and civilisation.",
"history india culture civilisation society"),

("The Alchemist", "Paulo Coelho", "Literature", "Fiction", "Beginner", 208, "English",
"A fictional journey about dreams and self-discovery.",
"fiction adventure dreams motivation literature"),

("The Origin of Species", "Charles Darwin", "Biology", "Science", "Advanced", 500, "English",
"A foundational scientific work about evolution.",
"biology evolution natural selection science animals"),

("Cosmos", "Carl Sagan", "Physics", "Science", "Intermediate", 365, "English",
"Explore the universe and humanity's place within it.",
"space astronomy physics universe science"),

("The Psychology of Money", "Morgan Housel", "Economics", "Finance", "Beginner", 256, "English",
"Understand human behaviour and financial decisions.",
"money economics finance psychology business"),

("The Little Prince", "Antoine de Saint-Exupery", "Literature", "Fiction", "Beginner", 96, "English",
"A philosophical story about friendship and imagination.",
"fiction philosophy friendship adventure literature"),

("Silent Spring", "Rachel Carson", "Biology", "Environment", "Intermediate", 400, "English",
"An influential book about environmental conservation.",
"biology environment nature ecology pollution"),

("The Time Machine", "H. G. Wells", "Literature", "Science Fiction", "Beginner", 118, "English",
"A scientist travels into the distant future.",
"fiction science technology adventure time"),

("Surely You're Joking, Mr. Feynman!", "Richard Feynman", "Physics", "Biography", "Intermediate", 350, "English",
"Interesting experiences from the life of physicist Richard Feynman.",
"physics science biography mathematics curiosity"),

("The Wright Brothers", "David McCullough", "History", "Biography", "Intermediate", 320, "English",
"The story of the pioneers of powered flight.",
"history technology engineering aviation biography"),

("The Martian", "Andy Weir", "Science", "Science Fiction", "Intermediate", 369, "English",
"A science-fiction survival story set on Mars.",
"space science fiction astronomy technology adventure"),

("Animal Farm", "George Orwell", "Literature", "Fiction", "Intermediate", 112, "English",
"A political allegory exploring power and society.",
"fiction politics society literature philosophy"),

("The Gene", "Siddhartha Mukherjee", "Biology", "Science", "Advanced", 592, "English",
"Explore genetics and the history of heredity.",
"biology genetics DNA science medicine"),

("Brief Answers to the Big Questions", "Stephen Hawking", "Physics", "Science", "Intermediate", 256, "English",
"Scientific discussions about humanity's biggest questions.",
"physics science technology universe philosophy"),

("The Diary of a Young Girl", "Anne Frank", "History", "Biography", "Intermediate", 283, "English",
"The diary of a young girl during World War II.",
"history biography world war literature society"),

("Around the World in Eighty Days", "Jules Verne", "Literature", "Adventure", "Beginner", 240, "English",
"An exciting journey around the world.",
"adventure travel fiction geography exploration"),

("The Hobbit", "J. R. R. Tolkien", "Literature", "Fantasy", "Intermediate", 310, "English",
"A fantasy adventure involving a hobbit and a dragon.",
"fantasy adventure fiction mythology dragons"),

("The Blue Umbrella", "Ruskin Bond", "Literature", "Fiction", "Beginner", 96, "English",
"A charming story set in the hills of India.",
"fiction india nature village literature"),

("The Story of My Experiments with Truth", "Mahatma Gandhi", "History", "Biography", "Intermediate", 448, "English",
"The autobiography of Mahatma Gandhi.",
"history india biography philosophy society"),

("The Feynman Lectures on Physics", "Richard Feynman", "Physics", "Education", "Advanced", 1552, "English",
"An extensive introduction to fundamental physics.",
"physics mathematics science education mechanics"),

("The Intelligent Investor", "Benjamin Graham", "Economics", "Finance", "Advanced", 640, "English",
"A classic introduction to investment principles.",
"economics finance business investment mathematics"),

("Harry Potter and the Philosopher's Stone", "J. K. Rowling", "Literature", "Fantasy", "Beginner", 223, "English",
"A young wizard discovers a magical world.",
"fiction fantasy magic adventure friendship"),

("The 7 Habits of Highly Effective People", "Stephen Covey", "Psychology", "Self Development", "Intermediate", 381, "English",
"Explore principles of personal effectiveness.",
"psychology motivation productivity habits development"),

("The Invisible Man", "H. G. Wells", "Literature", "Science Fiction", "Intermediate", 192, "English",
"A mysterious scientific experiment leads to unexpected consequences.",
"science fiction mystery technology adventure"),

("The Wonders of Life", "Ernst Haeckel", "Biology", "Science", "Advanced", 400, "English",
"Explore the diversity and complexity of living organisms.",
"biology evolution nature organisms science"),

("Gitanjali", "Rabindranath Tagore", "Literature", "Poetry", "Intermediate", 128, "English",
"A celebrated collection of philosophical poems.",
"poetry literature philosophy spirituality bengali"),

("Pather Panchali", "Bibhutibhushan Bandyopadhyay", "Literature", "Fiction", "Intermediate", 300, "Bengali",
"A classic Bengali novel depicting rural life and childhood.",
"bengali fiction india village literature nature"),

("Abol Tabol", "Sukumar Ray", "Literature", "Poetry", "Beginner", 100, "Bengali",
"A beloved collection of humorous Bengali nonsense poems.",
"bengali poetry humour literature imagination"),

("The Jungle Book", "Rudyard Kipling", "Literature", "Adventure", "Beginner", 224, "English",
"Stories about Mowgli and the animals of the jungle.",
"adventure animals nature fiction wildlife"),

("Flatland", "Edwin Abbott Abbott", "Mathematics", "Science Fiction", "Intermediate", 96, "English",
"A fictional exploration of dimensions and geometry.",
"mathematics geometry science fiction dimensions"),

("The Elements of Computing Systems", "Noam Nisan and Shimon Schocken", "Computer Science", "Education", "Advanced", 352, "English",
"Understand the foundations of computer systems.",
"computer science programming hardware software technology"),

("The Magic of Reality", "Richard Dawkins", "Science", "Education", "Intermediate", 272, "English",
"Explore scientific explanations behind natural phenomena.",
"science biology physics nature education"),

("The Adventures of Sherlock Holmes", "Arthur Conan Doyle", "Literature", "Mystery", "Intermediate", 307, "English",
"A collection of mysteries featuring Sherlock Holmes.",
"mystery detective fiction investigation literature"),

("1984", "George Orwell", "Literature", "Dystopian Fiction", "Intermediate", 328, "English",
"A dystopian novel exploring surveillance and freedom.",
"fiction politics society mystery dystopia"),

("To Kill a Mockingbird", "Harper Lee", "Literature", "Fiction", "Intermediate", 336, "English",
"A novel exploring justice, childhood and society.",
"fiction society justice literature history"),

("The Da Vinci Code", "Dan Brown", "Literature", "Mystery", "Intermediate", 489, "English",
"A mystery involving historical clues and secret societies.",
"mystery history adventure puzzles fiction"),

("Sapiens", "Yuval Noah Harari", "History", "Non-Fiction", "Advanced", 443, "English",
"An exploration of human history and civilisation.",
"history anthropology science humanity society"),

("The Power of Habit", "Charles Duhigg", "Psychology", "Self Development", "Intermediate", 371, "English",
"Explore the science behind habits and behaviour.",
"psychology habits motivation behaviour productivity"),

("The Fault in Our Stars", "John Green", "Literature", "Romance", "Intermediate", 313, "English",
"A contemporary fictional story about friendship and love.",
"fiction romance friendship emotions literature"),

("The Old Man and the Sea", "Ernest Hemingway", "Literature", "Fiction", "Intermediate", 127, "English",
"A classic story of determination and perseverance.",
"fiction adventure literature determination nature"),

("Devdas", "Sarat Chandra Chattopadhyay", "Literature", "Fiction", "Intermediate", 200, "Bengali",
"A famous Bengali literary novel about love and society.",
"bengali fiction literature society romance"),

("Chander Pahar", "Bibhutibhushan Bandyopadhyay", "Literature", "Adventure", "Intermediate", 250, "Bengali",
"An adventurous journey through the wilderness of Africa.",
"bengali adventure fiction nature exploration"),

("Feluda: The Golden Fortress", "Satyajit Ray", "Literature", "Mystery", "Beginner", 180, "Bengali",
"A detective adventure featuring the famous Bengali detective Feluda.",
"bengali mystery detective adventure puzzles"),

("Byomkesh Bakshi Stories", "Sharadindu Bandyopadhyay", "Literature", "Mystery", "Intermediate", 250, "Bengali",
"Classic Bengali detective stories featuring Byomkesh Bakshi.",
"bengali mystery detective investigation fiction"),

("A Brief History of Nearly Everything", "Bill Bryson", "Science", "Non-Fiction", "Intermediate", 544, "English",
"An engaging journey through scientific discoveries.",
"science physics biology astronomy chemistry discovery"),

("The Code", "Charles Petzold", "Computer Science", "Technology", "Intermediate", 400, "English",
"Understand how computers work from their basic foundations.",
"computer science programming binary technology electronics"),

("The Innovators", "Walter Isaacson", "Computer Science", "Biography", "Intermediate", 560, "English",
"The stories of people who shaped the digital revolution.",
"technology computer science history innovation biography"),

("The Art of War", "Sun Tzu", "History", "Philosophy", "Intermediate", 273, "English",
"An ancient work exploring strategy and leadership.",
"history philosophy strategy leadership"),

("The Republic", "Plato", "Philosophy", "Philosophy", "Advanced", 416, "English",
"A philosophical discussion about justice and society.",
"philosophy society politics ethics knowledge"),

("The Immortals of Meluha", "Amish Tripathi", "Literature", "Fantasy", "Intermediate", 390, "English",
"A mythological fantasy inspired by Indian traditions.",
"indian mythology fantasy adventure fiction history"),

("Train to Pakistan", "Khushwant Singh", "History", "Historical Fiction", "Advanced", 192, "English",
"A historical novel set during the Partition of India.",
"india history partition society fiction"),

("The Blue Planet", "Andrew Byatt", "Biology", "Nature", "Intermediate", 288, "English",
"Explore marine life and the fascinating underwater world.",
"biology ocean marine animals nature environment"),

("The Art of Statistics", "David Spiegelhalter", "Mathematics", "Education", "Advanced", 448, "English",
"Learn how statistics helps us understand the world.",
"mathematics statistics data science probability"),

("Atomic Habits", "James Clear", "Psychology", "Self Development", "Beginner", 320, "English",
"Learn how small habits can create remarkable improvements.",
"psychology habits productivity motivation personal growth"),

("The Great Gatsby", "F. Scott Fitzgerald", "Literature", "Fiction", "Intermediate", 180, "English",
"A classic novel about ambition, wealth and the American dream.",
"fiction literature society romance ambition"),

("Pride and Prejudice", "Jane Austen", "Literature", "Romance", "Intermediate", 432, "English",
"A classic story of love, family and social expectations.",
"literature romance society fiction relationships"),

("The Complete Sherlock Holmes", "Arthur Conan Doyle", "Literature", "Mystery", "Advanced", 1000, "English",
"A collection of detective adventures and investigations.",
"mystery detective investigation crime literature"),

("Gora", "Rabindranath Tagore", "Literature", "Fiction", "Advanced", 500, "Bengali",
"A Bengali novel exploring identity, society and nationalism.",
"bengali literature india philosophy society identity"),

("Aranyak", "Bibhutibhushan Bandyopadhyay", "Literature", "Nature", "Intermediate", 300, "Bengali",
"A literary exploration of forests and rural life.",
"bengali nature forest environment fiction india"),

("The Guide", "R. K. Narayan", "Literature", "Fiction", "Intermediate", 220, "English",
"A novel about transformation, identity and human relationships.",
"fiction india society literature philosophy"),

("The White Tiger", "Aravind Adiga", "Literature", "Fiction", "Advanced", 276, "English",
"A novel examining ambition, class and modern Indian society.",
"india fiction society economics literature"),

("The Fault in Our Stars", "John Green", "Literature", "Romance", "Intermediate", 313, "English",
"A story of friendship, love and personal experiences.",
"romance fiction friendship emotions literature"),

("The Brain That Changes Itself", "Norman Doidge", "Psychology", "Science", "Advanced", 448, "English",
"Explore the science of brain plasticity and learning.",
"psychology neuroscience brain biology science"),

]


# Remove duplicate titles

seen = set()
unique_books = []

for book in raw_books:
    if book[0] not in seen:
        unique_books.append(book)
        seen.add(book[0])

df = pd.DataFrame(
    unique_books,
    columns=[
        "Title", "Author", "Subject", "Genre",
        "Level", "Pages", "Language",
        "Description", "Tags"
    ]
)


# ============================================================
# 4. SESSION STATE
# ============================================================

if "reading_list" not in st.session_state:
    st.session_state.reading_list = []

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "surprise_book" not in st.session_state:
    st.session_state.surprise_book = None


# ============================================================
# 5. BOOK ICONS
# ============================================================

genre_icons = {
    "Science": "🔬",
    "Nature": "🌿",
    "Biography": "👤",
    "Fiction": "📖",
    "Fantasy": "🪄",
    "Mystery": "🔎",
    "Adventure": "🧭",
    "Poetry": "✒️",
    "Finance": "💰",
    "Technology": "💻",
    "Environment": "🌍",
    "Education": "🎓",
    "Self Development": "🌱",
    "Science Fiction": "🚀",
    "Philosophy": "💭",
    "Romance": "❤️",
    "History": "🏛️",
    "Non-Fiction": "📚",
    "Dystopian Fiction": "🌆",
    "Historical Fiction": "📜"
}


def book_icon(genre):
    return genre_icons.get(genre, "📚")


# ============================================================
# 6. BOOK OF THE DAY
# ============================================================

def get_daily_book():

    index = date.today().toordinal() % len(df)

    return df.iloc[index].to_dict()


daily_book = get_daily_book()


# ============================================================
# 7. TRENDING BOOKS
# ============================================================

trending_titles = [
    "The Alchemist",
    "Atomic Habits",
    "The Psychology of Money",
    "Wings of Fire",
    "Sapiens",
    "The Hobbit",
    "Harry Potter and the Philosopher's Stone",
    "The Martian"
]

trending_books = df[
    df["Title"].isin(trending_titles)
].to_dict("records")


# ============================================================
# 8. AI RECOMMENDATION ENGINE
# ============================================================

@st.cache_resource
def create_recommendation_model():

    content = (
        df["Title"] + " " +
        df["Author"] + " " +
        df["Subject"] + " " +
        df["Genre"] + " " +
        df["Description"] + " " +
        df["Tags"]
    )

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        max_features=5000
    )

    vectors = vectorizer.fit_transform(content)

    return vectorizer, vectors


vectorizer, book_vectors = create_recommendation_model()


def recommend_books(
    subjects,
    interests,
    genres,
    level,
    length,
    language
):

    profile = " ".join(
        subjects + interests + genres
    )

    if level != "Any":
        profile += " " + level

    profile_vector = vectorizer.transform([profile])

    similarity = cosine_similarity(
        profile_vector,
        book_vectors
    )[0]

    results = []

    for index, book in df.iterrows():

        if language != "Any" and book["Language"] != language:
            continue

        score = float(similarity[index]) * 65

        reasons = []

        if book["Subject"] in subjects:
            score += 15
            reasons.append("Matches your preferred subject")

        if book["Genre"] in genres:
            score += 10
            reasons.append("Matches your preferred genre")

        if level != "Any" and book["Level"] == level:
            score += 5
            reasons.append("Matches your reading level")

        if length == "Short" and book["Pages"] <= 150:
            score += 5
            reasons.append("Matches your preferred book length")

        elif length == "Medium" and 150 < book["Pages"] <= 400:
            score += 5
            reasons.append("Matches your preferred book length")

        elif length == "Long" and book["Pages"] > 400:
            score += 5
            reasons.append("Matches your preferred book length")

        elif length == "Any":
            score += 5

        tag_text = (
            book["Tags"] + " " +
            book["Description"]
        ).lower()

        for interest in interests:

            if interest.lower() in tag_text:
                score += 2
                reasons.append(
                    "Related to " + interest
                )

        score = min(round(score), 100)

        if not reasons:
            reasons.append(
                "Matches your overall reading interests"
            )

        results.append({
            "Title": book["Title"],
            "Author": book["Author"],
            "Subject": book["Subject"],
            "Genre": book["Genre"],
            "Level": book["Level"],
            "Pages": book["Pages"],
            "Language": book["Language"],
            "Description": book["Description"],
            "Score": score,
            "Reasons": list(dict.fromkeys(reasons))
        })

    results.sort(
        key=lambda x: x["Score"],
        reverse=True
    )

    return results


# ============================================================
# 9. ADD TO BOOKSHELF
# ============================================================

def add_to_reading_list(title):

    if title not in st.session_state.reading_list:

        st.session_state.reading_list.append(title)

        st.toast(
            "Book added to your bookshelf!",
            icon="❤️"
        )

    else:

        st.toast(
            "This book is already saved!",
            icon="📚"
        )


# ============================================================
# 10. BOOK CARD
# ============================================================

def display_book_card(book, key):

    with st.container(border=True):

        st.markdown(
            f"<div style='font-size:42px; text-align:center; "
            f"padding:12px;'>{book_icon(book['Genre'])}</div>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"### {book['Title']}"
        )

        st.caption(
            f"By {book['Author']}"
        )

        st.markdown(
            f"**{book['Subject']}** · {book['Genre']}"
        )

        st.write(book["Description"])

        st.caption(
            f"{book['Level']} · {book['Pages']} pages · "
            f"{book['Language']}"
        )

        with st.expander("More book details"):

            st.write("**Author:**", book["Author"])
            st.write("**Subject:**", book["Subject"])
            st.write("**Genre:**", book["Genre"])
            st.write("**Difficulty:**", book["Level"])
            st.write("**Pages:**", book["Pages"])
            st.write("**Language:**", book["Language"])

        if st.button(
            "＋ Add to Bookshelf",
            key=key,
            use_container_width=True
        ):
            add_to_reading_list(book["Title"])


# ============================================================
# 11. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown("## 📚 Smart Library")

    st.caption("Your personal book discovery space")

    st.divider()

    st.markdown("### 📊 Library Statistics")

    st.metric("Total Books", len(df))

    st.metric(
        "Subjects",
        df["Subject"].nunique()
    )

    st.metric(
        "Genres",
        df["Genre"].nunique()
    )

    st.metric(
        "My Saved Books",
        len(st.session_state.reading_list)
    )

    st.divider()

    st.markdown("### 🎲 Feeling Adventurous?")

    if st.button(
        "Surprise Me!",
        use_container_width=True
    ):

        st.session_state.surprise_book = (
            df.sample(1).iloc[0].to_dict()
        )

    if st.session_state.surprise_book:

        surprise = st.session_state.surprise_book

        st.markdown("#### " + surprise["Title"])

        st.caption("By " + surprise["Author"])

        if st.button(
            "Add Surprise Book",
            key="surprise_add"
        ):
            add_to_reading_list(surprise["Title"])



# ============================================================
# 12. MAIN WELCOME BANNER
# ============================================================

st.html("""
<div class="hero-banner">
    <div class="section-label">
        THE ART OF READING
    </div>

    <h1>📚 The Smart Library</h1>

    <p>
        Every book has a story.
        Find the one that speaks to you.
    </p>

    <p>
        DISCOVER &nbsp; · &nbsp;
        EXPLORE &nbsp; · &nbsp;
        IMAGINE &nbsp; · &nbsp;
        LEARN
    </p>
</div>
""")



# ============================================================
# 13. QUICK STATISTICS
# ============================================================

st.markdown(
    '<div class="section-label">YOUR LIBRARY AT A GLANCE</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

c1.metric("📚 Books", len(df))
c2.metric("📖 Subjects", df["Subject"].nunique())
c3.metric("✨ Genres", df["Genre"].nunique())
c4.metric("❤️ Saved", len(st.session_state.reading_list))

st.divider()


# ============================================================
# 14. BOOK OF THE DAY
# ============================================================

st.markdown(
    '<div class="section-label">DAILY INSPIRATION</div>',
    unsafe_allow_html=True
)

st.markdown("## ✦ Book of the Day")

st.caption(
    "A new book to discover every day."
)

col1, col2 = st.columns([1, 3])

with col1:

    st.markdown(
        f"""
        <div style="
            background:linear-gradient(145deg,#234536,#52765B);
            border:4px solid #C6A45B;
            border-radius:12px;
            padding:30px 12px;
            text-align:center;
            color:#FFF9E9;
            min-height:180px;
        ">
            <div style="font-size:45px;">{book_icon(daily_book['Genre'])}</div>
            <div style="font-family:Georgia;font-size:18px;">
                THE DAILY<br>READ
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:

    st.markdown(
        f"### {daily_book['Title']}"
    )

    st.markdown(
        f"**By {daily_book['Author']}**"
    )

    st.write(daily_book["Description"])

    st.caption(
        f"{daily_book['Subject']} · "
        f"{daily_book['Genre']} · "
        f"{daily_book['Pages']} pages"
    )

    if st.button(
        "＋ Add to My Bookshelf",
        key="daily_add"
    ):
        add_to_reading_list(daily_book["Title"])

st.divider()


# ============================================================
# 15. TRENDING READS
# ============================================================

st.markdown(
    '<div class="section-label">POPULAR PICKS</div>',
    unsafe_allow_html=True
)

st.markdown("## ✦ Trending Reads")

st.caption(
    "A curated selection of books worth exploring."
)

trending_columns = st.columns(4)

for index, book in enumerate(trending_books):

    with trending_columns[index % 4]:

        display_book_card(
            book,
            f"trending_{index}"
        )

st.divider()


# ============================================================
# 16. MAIN NAVIGATION
# ============================================================

tab_recommend, tab_explore, tab_bookshelf = st.tabs([
    "✦ Recommendations",
    "⌕ Explore Library",
    "♡ My Bookshelf"
])


# ============================================================
# TAB 1: PERSONALIZED RECOMMENDATIONS
# ============================================================

with tab_recommend:

    st.markdown("## Discover Your Next Read")

    st.write(
        "Tell us about your interests and reading preferences. "
        "Our recommendation engine will find suitable books."
    )

    with st.form("recommendation_form"):

        col1, col2 = st.columns(2)

        with col1:

            selected_subjects = st.multiselect(
                "Favourite Subjects",
                sorted(df["Subject"].unique())
            )

            selected_interests = st.multiselect(
                "Topics You Enjoy",
                [
                    "Science",
                    "Technology",
                    "Nature",
                    "Mystery",
                    "Adventure",
                    "Human Behaviour",
                    "History",
                    "Space",
                    "Fantasy",
                    "Personal Growth",
                    "Philosophy",
                    "Society",
                    "Genetics",
                    "Mathematics",
                    "Environment",
                    "Programming"
                ]
            )

            selected_genres = st.multiselect(
                "Preferred Genres",
                sorted(df["Genre"].unique())
            )

        with col2:

            selected_level = st.selectbox(
                "Reading Difficulty",
                ["Any", "Beginner", "Intermediate", "Advanced"]
            )

            selected_length = st.selectbox(
                "Preferred Book Length",
                ["Any", "Short", "Medium", "Long"]
            )

            selected_language = st.selectbox(
                "Preferred Language",
                ["Any"] + sorted(df["Language"].unique())
            )

        submitted = st.form_submit_button(
            "✦ Find My Books",
            use_container_width=True
        )

    if submitted:

        results = recommend_books(
            selected_subjects,
            selected_interests,
            selected_genres,
            selected_level,
            selected_length,
            selected_language
        )

        st.session_state.recommendations = results

    if st.session_state.recommendations is not None:

        results = st.session_state.recommendations

        st.divider()

        st.markdown("### ✨ Your Recommendations")

        st.caption(
            f"{len(results)} matching books found."
        )

        if not results:

            st.info("No matching books found.")

        else:

            for index, book in enumerate(results):

                with st.container(border=True):

                    c1, c2 = st.columns([3, 1])

                    with c1:

                        st.markdown(
                            f"### {book['Title']}"
                        )

                        st.caption(
                            "By " + book["Author"]
                        )

                        st.write(book["Description"])

                        st.caption(
                            f"{book['Subject']} · "
                            f"{book['Genre']} · "
                            f"{book['Level']}"
                        )

                        with st.expander(
                            "Why was this book recommended?"
                        ):

                            for reason in book["Reasons"]:
                                st.write("• " + reason)

                    with c2:

                        st.metric(
                            "Match Score",
                            f"{book['Score']}%"
                        )

                        st.progress(
                            book["Score"] / 100
                        )

                        if st.button(
                            "＋ Save",
                            key=f"rec_{index}"
                        ):
                            add_to_reading_list(
                                book["Title"]
                            )


# ============================================================
# TAB 2: EXPLORE LIBRARY
# ============================================================

with tab_explore:

    st.markdown("## 📖 Explore the Library")

    st.write(
        "Browse our complete collection of books."
    )

    search_text = st.text_input(
        "⌕ Search Books",
        placeholder="Search by title, author, subject or topic..."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        subject_filter = st.selectbox(
            "Subject",
            ["All"] + sorted(df["Subject"].unique()),
            key="subject_filter"
        )

    with col2:

        genre_filter = st.selectbox(
            "Genre",
            ["All"] + sorted(df["Genre"].unique()),
            key="genre_filter"
        )

    with col3:

        language_filter = st.selectbox(
            "Language",
            ["All"] + sorted(df["Language"].unique()),
            key="language_filter"
        )

    filtered = df.copy()

    if search_text:

        mask = (
            filtered["Title"].str.contains(
                search_text, case=False, na=False
            )
            |
            filtered["Author"].str.contains(
                search_text, case=False, na=False
            )
            |
            filtered["Subject"].str.contains(
                search_text, case=False, na=False
            )
            |
            filtered["Genre"].str.contains(
                search_text, case=False, na=False
            )
            |
            filtered["Tags"].str.contains(
                search_text, case=False, na=False
            )
            |
            filtered["Description"].str.contains(
                search_text, case=False, na=False
            )
        )

        filtered = filtered[mask]

    if subject_filter != "All":

        filtered = filtered[
            filtered["Subject"] == subject_filter
        ]

    if genre_filter != "All":

        filtered = filtered[
            filtered["Genre"] == genre_filter
        ]

    if language_filter != "All":

        filtered = filtered[
            filtered["Language"] == language_filter
        ]

    st.divider()

    st.write(
        f"**{len(filtered)} books found**"
    )

    if filtered.empty:

        st.info(
            "No books found. Try changing your search."
        )

    else:

        columns = st.columns(3)

        for index, (_, book) in enumerate(
            filtered.iterrows()
        ):

            with columns[index % 3]:

                display_book_card(
                    book.to_dict(),
                    f"explore_{index}"
                )


# ============================================================
# TAB 3: MY BOOKSHELF
# ============================================================

with tab_bookshelf:

    st.markdown("## ❤️ My Bookshelf")

    st.write(
        "Your personal collection of saved books."
    )

    reading_list = st.session_state.reading_list

    if not reading_list:

        st.info(
            "Your bookshelf is empty. "
            "Explore the library and add some books!"
        )

    else:

        st.success(
            f"You have saved {len(reading_list)} books."
        )

        for index, title in enumerate(reading_list):

            book_data = df[
                df["Title"] == title
            ]

            if book_data.empty:
                continue

            book = book_data.iloc[0].to_dict()

            with st.container(border=True):

                col1, col2 = st.columns([3, 1])

                with col1:

                    st.markdown(
                        f"### {book['Title']}"
                    )

                    st.caption(
                        "By " + book["Author"]
                    )

                    st.write(
                        book["Description"]
                    )

                    st.caption(
                        f"{book['Subject']} · "
                        f"{book['Genre']} · "
                        f"{book['Pages']} pages"
                    )

                with col2:

                    st.markdown(
                        f"<div style='font-size:38px;text-align:center;'>"
                        f"{book_icon(book['Genre'])}</div>",
                        unsafe_allow_html=True
                    )

                    if st.button(
                        "Remove",
                        key=f"remove_{index}"
                    ):

                        st.session_state.reading_list.remove(
                            title
                        )

                        st.rerun()

        st.divider()

        if st.button(
            "Clear Entire Bookshelf"
        ):

            st.session_state.reading_list = []

            st.rerun()



# ============================================================
# 17. FOOTER
# ============================================================

st.html("<div style='height:32px'></div>")

st.html("""
<div class="footer">
    <h3>📚 The Smart Library</h3>

    <p>
        A world of knowledge, one book at a time.
    </p>

    <p>
        DISCOVER &nbsp; · &nbsp;
        EXPLORE &nbsp; · &nbsp;
        READ
    </p>

    <small>
        SMART LIBRARY RECOMMENDATION SYSTEM
        <br><br>
        An AI-Based Educational Project
    </small>
</div>
""")
