"""Local Streamlit demo using only fictional titles and ratings."""
import streamlit as st
from recommender import Rating, Recommender

MOVIES = {'1':('Orbit Station',('Sci-fi',)), '2':('The Quiet Lake',('Drama',)),
          '3':('Lantern Road',('Adventure','Drama')), '4':('Moon Cartographers',('Sci-fi','Adventure')),
          '5':('A Small Cafe',('Comedy',)), '6':('The Last Orchard',('Drama',))}
DATA = [Rating('a','1',5,'2024-01-01'),Rating('a','2',2,'2024-01-02'),
        Rating('b','3',5,'2024-01-01'),Rating('b','4',4,'2024-01-02'),
        Rating('c','5',4,'2024-01-01'),Rating('c','6',3,'2024-01-02')]
st.set_page_config(page_title='Movie Recommendation Lab',page_icon='🎬')
st.title('Movie Recommendation Lab')
st.caption('Fictional sample data. This reference hybrid is not the trained Netflix matrix-factorization model.')
choices=st.multiselect('Select movies you enjoyed',list(MOVIES),format_func=lambda m:MOVIES[m][0])
model=Recommender(DATA+[Rating('visitor',m,5,'2024-02-01') for m in choices],{m:v[1] for m,v in MOVIES.items()})
st.subheader('Recommendations')
for m in model.recommend('visitor',5):
    st.markdown(f"**{MOVIES[m][0]}** — {', '.join(MOVIES[m][1])}")
    st.caption(f"Reference score: {model.predict('visitor',m):.2f}/5")
if not choices: st.info('Cold start: recommendations use training popularity.')
