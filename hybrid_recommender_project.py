import random

import pandas as pd


pd.set_option('display.max_columns', 500)
movie = pd.read_csv('/Users/kubranurbozkus/PycharmProjects/HybridRecommender/datasets/movie.csv')
rating = pd.read_csv("/Users/kubranurbozkus/PycharmProjects/HybridRecommender/datasets/rating.csv")

df = pd.merge(movie, rating, how='left', on='movieId')
print(df.head())

vote_counts = df['title'].value_counts()
 #Oy sayısı 1000'in altında olan filmleri listele
low_votes = vote_counts[vote_counts < 1000].index.tolist()

#print("1000'in altında oy alan filmler:", low_votes)

# 3️⃣ Bu filmleri veri setinden çıkar
df_filtered = df[~df['title'].isin(low_votes)]

#print(df_filtered)

user_movie_df = df.pivot_table(index='userId', columns='title', values='rating')
#print("******TABLO*******", user_movie_df.head(5))

random_user = random.choice(df['userId'].unique())
print(random_user)

random_user_df = df[df['userId'] == random_user].copy()
# 2. Artık bu yeni değişkeni (random_user_df) kullanabilirsiniz:
#print("Rastgele kullanıcı ID:", random_user)
#print(random_user_df.head()) # İlk 5 satırı görüntülemek için

movies_watched = random_user_df['title'].unique().tolist()
#print(movies_watched)

movies_watched_df = user_movie_df[movies_watched]

#print(movies_watched_df.head())

# Her bir kullanıcının, seçilen kullanıcının izlediği filmlerden kaçını izlediğini bulalım
user_movie_count = user_movie_df[movies_watched].notnull().sum(axis=1).reset_index()

# Kolon isimlerini düzenleyelim
user_movie_count.columns = ['userId', 'common_movie_count']

print(user_movie_count.head())

movie_count = len(movies_watched)
# Ortak izlenen film oranını hesapla
user_movie_count['ratio'] = user_movie_count['common_movie_count'] / movie_count

# %60 ve üzeri izleyen kullanıcıları filtrele
users_same_movies = user_movie_count[user_movie_count['ratio'] >= 0.6]['userId'].tolist()

#print("Benzer kullanıcı ID'leri:", users_same_movies)

# Benzer kullanıcıların verilerini filtrele
final_df = user_movie_df[user_movie_df.index.isin(users_same_movies)]

print(final_df.head())

# Seçili kullanıcı ile diğer kullanıcılar arasındaki korelasyonu hesapla
user_corr = final_df.T.corrwith(final_df.loc[random_user])

# Korelasyon sonuçlarını DataFrame haline getir
corr_df = pd.DataFrame(user_corr, columns=["corr"])

# NaN değerleri çıkar
corr_df.dropna(inplace=True)

# Korelasyonu 0.65'ten yüksek olan kullanıcıları filtrele
top_users = corr_df[corr_df["corr"] > 0.65].sort_values(by="corr", ascending=False)

print(top_users.head())

# top_users dataframe'indeki index (userId) bilgisini sütuna çevirelim
top_users = top_users.reset_index()

# userId sütununu açıkça belirtelim
top_users.rename(columns={"index": "userId"}, inplace=True)

# top_users ile rating veri setini userId üzerinden birleştirelim
top_users_ratings = top_users.merge(rating, how="inner", on="userId")

print(top_users_ratings.head())

top_users_ratings["weighted_rating"] = top_users_ratings["corr"] * top_users_ratings["rating"]

print(top_users_ratings.head())

# Film bazında weighted rating ortalamasını al
recommendation_df = top_users_ratings.groupby("movieId").agg({"weighted_rating": "mean"}).reset_index()

# Ortalamaya göre büyükten küçüğe sırala
recommendation_df = recommendation_df.sort_values("weighted_rating", ascending=False)

print(recommendation_df.head())

#recommendation_df içerisinde weighted rating'i 3.5'ten büyük olan filmleri seçiniz ve weighted rating’e göre sıralayınız.

# weighted_rating değeri 3.5'ten büyük olan filmleri seç
recommended_movies = recommendation_df[recommendation_df["weighted_rating"] > 3.5]

# weighted_rating'e göre büyükten küçüğe sırala
recommended_movies = recommended_movies.sort_values("weighted_rating", ascending=False)

print(recommended_movies.head())

# recommended_movies ile movie veri setini movieId üzerinden birleştir
final_recommendations = recommended_movies.merge(movie[["movieId", "title"]], on="movieId", how="left")

# En yüksek weighted_rating'e sahip ilk 5 filmi seç
top_5_movies = final_recommendations.head(5)

print(top_5_movies)





































