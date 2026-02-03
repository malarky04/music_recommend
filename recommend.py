import pandas as pd
import numpy as np
import random
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer
import warnings

warnings.filterwarnings('ignore')


class MusicRecommender:

    def __init__(self):
        self.song_with_tags_df = None
        self.tag_vectorizer = None
        self.song_features = None
        self.user_playlist_ids = set()

    def load_and_preprocess_data(self, song_path='/m/data/processed_song.csv',
                                 songlist2songs_path='/m/data/songlist2songs.csv'):
        print("加载数据")
        # 读取数据
        song_df = pd.read_csv(song_path)
        songlist2songs_df = pd.read_csv(songlist2songs_path)

        # 处理歌曲数据缺失值
        song_df_clean = song_df.dropna(subset=['歌曲名', '歌手名'])
        print(f"原始歌曲数量: {len(song_df)}")
        print(f"清理后歌曲数量: {len(song_df_clean)}")

        # 为歌曲分配标签
        print(f"\n为歌曲分配标签")
        song_tags_dict = {}

        for _, row in songlist2songs_df.iterrows():
            song_id = row['歌曲ID']
            song_name = row['歌曲名']
            singer_name = row['歌手名']
            labels = row['Labels']
            popularity = row['热度']

            # 处理热度字段
            try:
                popularity_val = float(popularity)
                popularity_val = max(0.0, min(100.0, popularity_val))
            except:
                popularity_val = 50.0

            if pd.isna(labels) or str(labels).strip() == '':
                continue

            # 提取标签
            tags = [tag.strip() for tag in str(labels).split(',') if tag.strip()]
            if not tags:
                continue

            if song_id not in song_tags_dict:
                song_tags_dict[song_id] = {
                    '歌曲ID': song_id,
                    '歌曲名': song_name,
                    '歌手名': singer_name,
                    '热度': popularity_val,
                    '标签集合': set(),
                    '标签字符串': ''
                }

            song_tags_dict[song_id]['标签集合'].update(tags)

        # 转换为DataFrame
        song_with_tags_df = pd.DataFrame(list(song_tags_dict.values()))
        song_with_tags_df['标签字符串'] = song_with_tags_df['标签集合'].apply(
            lambda x: ' '.join(x) if x else ''
        )

        # 过滤无标签歌曲
        song_with_tags_df = song_with_tags_df[song_with_tags_df['标签字符串'] != '']

        print(f"带有标签的歌曲数量: {len(song_with_tags_df)}")
        print(f"热度值范围: {song_with_tags_df['热度'].min():.1f} - {song_with_tags_df['热度'].max():.1f}")

        self.song_with_tags_df = song_with_tags_df
        return song_with_tags_df

    def build_feature_matrix(self):
        print(f"\n构建特征矩阵")

        if self.song_with_tags_df is None:
            raise ValueError("请先调用load_and_preprocess_data加载数据")

        # 标签One-Hot编码
        self.tag_vectorizer = CountVectorizer(
            tokenizer=lambda x: x.split(),
            lowercase=False
        )

        tag_matrix = self.tag_vectorizer.fit_transform(self.song_with_tags_df['标签字符串'])
        tag_names = self.tag_vectorizer.get_feature_names_out()

        print(f"总标签数量: {len(tag_names)}")
        print(f"前10个标签: {tag_names[:10]}")

        # 标准化热度特征
        scaler = StandardScaler()
        popularity_scaled = scaler.fit_transform(
            self.song_with_tags_df['热度'].values.reshape(-1, 1)
        )

        # 合并特征
        tag_matrix_dense = tag_matrix.toarray()
        song_features = np.hstack([tag_matrix_dense, popularity_scaled * 0.1])

        print(f"特征矩阵形状: {song_features.shape}")
        print(f"特征维度: {song_features.shape[1]} (标签特征: {len(tag_names)}, 热度特征: 1)")

        self.song_features = song_features
        return song_features

    def generate_user_playlist(self, playlist_size=10, random_seed=42):
        print(f"\n生成用户歌单")

        # 设置随机种子
        random.seed(random_seed)
        np.random.seed(random_seed)

        # 选择热门歌曲作为候选
        hot_songs = self.song_with_tags_df[self.song_with_tags_df['热度'] >= 80]
        if len(hot_songs) < playlist_size:
            candidate_songs = self.song_with_tags_df
        else:
            candidate_songs = hot_songs

        # 随机选择歌曲
        song_indices = random.sample(range(len(candidate_songs)), playlist_size)
        user_playlist = candidate_songs.iloc[song_indices].copy()

        # 保存用户歌单ID
        self.user_playlist_ids = set(user_playlist['歌曲ID'].values)

        # 显示用户歌单
        print(f"生成的用户歌单（{playlist_size}首歌）:")
        print(f"{'序号':<4} {'歌曲名':<30} {'歌手名':<20} {'热度':<6} {'标签'}")

        for idx, (_, row) in enumerate(user_playlist.iterrows(), 1):
            tags = list(row['标签集合'])[:5]
            tag_str = ', '.join(tags)
            if len(row['标签集合']) > 5:
                tag_str += '...'

            song_name = row['歌曲名'][:28] + '...' if len(row['歌曲名']) > 30 else row['歌曲名']
            singer_name = row['歌手名'][:18] + '...' if len(row['歌手名']) > 20 else row['歌手名']

            print(f"{idx:<4} {song_name:<30} {singer_name:<20} {row['热度']:<6.0f} {tag_str}")


        # 计算用户歌单特征
        original_indices = []
        for song_id in user_playlist['歌曲ID']:
            idx = self.song_with_tags_df[self.song_with_tags_df['歌曲ID'] == song_id].index
            if len(idx) > 0:
                original_indices.append(idx[0])

        user_playlist_features = self.song_features[original_indices].mean(axis=0).reshape(1, -1)

        return user_playlist, user_playlist_features

    def recommend_similar_songs(self, user_playlist_features, top_n=10):
        print(f"\n推荐相似歌曲")

        # 计算余弦相似度
        similarities = cosine_similarity(user_playlist_features, self.song_features)[0]

        # 创建相似度DataFrame
        similarity_df = pd.DataFrame({
            '歌曲ID': self.song_with_tags_df['歌曲ID'],
            '歌曲名': self.song_with_tags_df['歌曲名'],
            '歌手名': self.song_with_tags_df['歌手名'],
            '热度': self.song_with_tags_df['热度'],
            '标签集合': self.song_with_tags_df['标签集合'],
            '相似度': similarities
        })

        # 排除用户歌单中的歌曲
        similarity_df = similarity_df[~similarity_df['歌曲ID'].isin(self.user_playlist_ids)]

        # 排序并取前N首
        similarity_df_sorted = similarity_df.sort_values(
            by=['相似度', '热度'],
            ascending=[False, False]
        ).head(top_n)

        # 显示推荐结果
        print(f"推荐的{top_n}首相似歌曲:")
        print(f"{'序号':<4} {'歌曲名':<30} {'歌手名':<20} {'相似度':<10} {'热度':<6} {'标签'}")

        for idx, (_, row) in enumerate(similarity_df_sorted.iterrows(), 1):
            tags = list(row['标签集合'])[:5]
            tag_str = ', '.join(tags)
            if len(row['标签集合']) > 5:
                tag_str += '...'

            song_name = row['歌曲名'][:28] + '...' if len(row['歌曲名']) > 30 else row['歌曲名']
            singer_name = row['歌手名'][:18] + '...' if len(row['歌手名']) > 20 else row['歌手名']

            print(f"{idx:<4} {song_name:<30} {singer_name:<20} {row['相似度']:<10.4f} {row['热度']:<6.0f} {tag_str}")


        return similarity_df_sorted

    def save_results(self, user_playlist, recommendations):
        print(f"\n保存推荐结果")

        # 保存用户歌单
        user_playlist_output = user_playlist[['歌曲ID', '歌曲名', '歌手名', '热度', '标签集合']].copy()
        user_playlist_output['标签'] = user_playlist_output['标签集合'].apply(lambda x: ', '.join(x))
        user_playlist_output = user_playlist_output.drop('标签集合', axis=1)
        user_playlist_output.to_csv('/m/data/user_playlist.csv', index=False, encoding='utf-8-sig')

        # 保存推荐结果
        recommendations_output = recommendations[['歌曲ID', '歌曲名', '歌手名', '热度', '相似度', '标签集合']].copy()
        recommendations_output['标签'] = recommendations_output['标签集合'].apply(lambda x: ', '.join(x))
        recommendations_output = recommendations_output.drop('标签集合', axis=1)
        recommendations_output.to_csv('/m/data/recommendation_results.csv', index=False, encoding='utf-8-sig')

        print(f"用户歌单已保存到: /m/data/user_playlist.csv")
        print(f"推荐结果已保存到: /m/data/recommendation_results.csv")

    def run_recommendation(self, playlist_size=10, top_n=10, random_seed=42):
        print(f"配置参数:")
        print(f"用户歌单大小: {playlist_size}首")
        print(f"推荐歌曲数量: {top_n}首")
        print()

        try:
            # 1. 加载数据
            self.load_and_preprocess_data()

            # 2. 构建特征矩阵
            self.build_feature_matrix()

            # 3. 生成用户歌单
            user_playlist, user_features = self.generate_user_playlist(
                playlist_size=playlist_size,
                random_seed=random_seed
            )

            # 4. 推荐相似歌曲
            recommendations = self.recommend_similar_songs(user_features, top_n=top_n)

            # 5. 保存结果
            self.save_results(user_playlist, recommendations)

            print(f"\n推荐完成")
            print(f"用户歌单大小: {playlist_size}首")
            print(f"推荐歌曲数量: {top_n}首")
            print(f"推荐依据: 标签相似度（主要） + 歌曲热度（次要）")
            print(f"相似度范围: {recommendations['相似度'].min():.4f} - {recommendations['相似度'].max():.4f}")

            return {
                'status': 'success',
                'user_playlist': user_playlist,
                'recommendations': recommendations
            }

        except Exception as e:
            print(f"\n推荐过程中出现错误: {str(e)}")
            return {
                'status': 'error',
                'error_message': str(e)
            }


# 主程序入口
if __name__ == "__main__":
    # 创建推荐器实例
    recommender = MusicRecommender()

    # 配置参数
    CONFIG = {
        'playlist_size': 200,  # 用户歌单大小
        'top_n': 10,  # 推荐歌曲数量
        'random_seed': 42  # 随机种子
    }

    # 运行推荐系统
    result = recommender.run_recommendation(**CONFIG)

    if result['status'] == 'success':
        print(f"\n推荐系统运行成功！")
        print(f"输出文件:")
        print(f"用户歌单: /m/data/user_playlist.csv")
        print(f"推荐结果: /m/data/recommendation_results.csv")
    else:
        print(f"\n推荐系统运行失败")
