# IMDb 영화 리뷰 감정 분석

IMDb 영화 리뷰를 긍정/부정으로 자동 분류하는 머신러닝 모델을 만든 프로젝트입니다.
TF-IDF로 텍스트를 벡터로 바꾸고 Random Forest로 분류하며, GridSearchCV로 하이퍼파라미터를 최적화했습니다.

## 전체 흐름

```
데이터 다운로드 → 텍스트 전처리 → TF-IDF 벡터화 → Random Forest 학습 (GridSearchCV)
→ 성능 평가 → 결과 시각화 → 새로운 리뷰 예측
```

| 단계 | 내용 |
|---|---|
| 1. 데이터 수집 | Stanford IMDb 데이터셋 자동 다운로드, 긍정/부정 1:1 샘플링 (학습 6,000개 / 테스트 600개) |
| 2. 전처리 | HTML 태그 제거, 부정·강조 표현 결합(`not good` → `notgood`), 특수문자 제거, 소문자 변환, 불용어 제거 |
| 3. 특성 추출 | `TfidfVectorizer(max_features=2500, ngram_range=(1, 3), min_df=2, max_df=0.8, sublinear_tf=True)` |
| 4. 모델 학습 | Random Forest + GridSearchCV (조합 72개, 3-fold 교차검증, F1 기준) |
| 5. 평가 | Accuracy, Precision, Recall, F1, classification report |
| 6. 시각화 | 혼동 행렬, 성능 지표, 특성 중요도, 클래스별 F1 |
| 7. 예측 | 새로운 리뷰 문장의 감정과 확신도 출력 |

## 결과

| 지표 | 값 |
|---|---|
| 정확도 (Accuracy) | 0.8317 |
| 정밀도 (Precision) | 0.8100 |
| 재현율 (Recall) | 0.8667 |
| F1-Score | 0.8374 |
| 교차검증 F1 | 0.8378 |

최적 파라미터: `n_estimators=200`, `max_depth=30`, `max_features='log2'`, `min_samples_split=5`, `min_samples_leaf=1`, `class_weight='balanced'`

## 실행 방법

### Google Colab
노트북을 Colab에서 열고 셀을 위에서부터 차례로 실행하면 됩니다.

### 로컬
```bash
pip install numpy scikit-learn matplotlib seaborn jupyter
pip install nltk pandas   # 추가 실험(adversarial/)에 필요
jupyter notebook imdb_sentiment_analysis.ipynb
```

첫 실행 때 데이터셋(약 80MB)을 내려받아 `./aclImdb/`에 압축을 풉니다. 이 폴더는 `.gitignore`로 저장소에서 제외되어 있습니다.

## 추가 실험: 모델 공격과 방어

단어 몇 개를 유의어로 바꿔 이 모델을 속이는 공격과, 그런 공격을 찾아내는 방어를 실험했습니다.

- **공격:** 리뷰 단어의 최대 10%를 바꾸자 정확도가 79.8%에서 34.2%로 떨어졌습니다. 다만 성공한 공격 20개를 직접 확인했을 때 뜻이 유지된 것은 9개였습니다.
- **방어:** 빠른 검사와 정밀 검사를 이어 붙인 하이브리드 방어는 두 종류의 공격을 각각 65.7%와 68.6% 찾아냈습니다.

자세한 내용: [adversarial/README.md](adversarial/README.md)

## 한계와 개선 방향

- **애매한 표현에 약함:** "It was okay, not great." 같은 중립적인 리뷰를 긍정으로 분류했습니다. 학습 데이터가 극단적인 평점(1–4점, 7–10점)으로만 이루어져 있기 때문입니다.
- **확신도가 낮음:** 감정이 분명한 문장도 확신도가 60% 안팎입니다.
- **개선 방향:** 학습 데이터 확대, 감정 사전 결합, BERT/RoBERTa 같은 사전학습 모델 도입, 긍정/중립/부정 3클래스 분류

## 데이터셋

[Large Movie Review Dataset (v1.0)](https://ai.stanford.edu/~amaas/data/sentiment/), Stanford AI Lab

```bibtex
@InProceedings{maas-EtAl:2011:ACL-HLT2011,
  author    = {Maas, Andrew L. and Daly, Raymond E. and Pham, Peter T. and Huang, Dan and Ng, Andrew Y. and Potts, Christopher},
  title     = {Learning Word Vectors for Sentiment Analysis},
  booktitle = {Proceedings of the 49th Annual Meeting of the Association for Computational Linguistics: Human Language Technologies},
  month     = {June},
  year      = {2011},
  address   = {Portland, Oregon, USA},
  publisher = {Association for Computational Linguistics},
  pages     = {142--150},
  url       = {http://www.aclweb.org/anthology/P11-1015}
}
```
