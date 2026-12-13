# Sprawozdanie laboratoryjne

**Przedmiot:** Uczenie głębokie w systemach rozpoznawania i przetwarzania mowy

**Zajęcia nr / temat:** 9 — Klasyfikacja tekstu i analiza sentymentu

**Autor / grupa:** Damian Skorupa / GL03

**Data:** 13.12.2026

## 1. Cel ćwiczenia

Sprawdzenie, czy model domenowy `bardsai/finance-sentiment-pl-base` lepiej rozpoznaje sentyment w wiadomościach finansowych niż model odniesienia `Voicelab/herbert-base-cased-sentiment` i jak radzi sobie poza swoją domeną. Dodatkowo porównanie obu modeli z klasyfikacją zero-shot opartą na NLI.

## 2. Metoda i implementacja

- **Narzędzia:** Google Colab z GPU T4, Hugging Face Transformers (`pipeline`), scikit-learn i pandas.
- **Modele:**
  - Voicelab (model odniesienia);
  - bardsai finance (model domenowy);
  - zero-shot `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` z szablonem `Wydźwięk tej wypowiedzi jest {}.` i `multi_label=False`.
- **Pliki:** notatnik `lab_9_Damian_Skorupa.ipynb`, tabela zdań z predykcjami `lab09_predykcje.csv`.
- **Dane:** 30 zdań oznaczonych ręcznie przed uruchomieniem modeli.
  - Część ogólna (codzienne sytuacje) i część finansowa: po 15 zdań, po 5 z każdej klasy.
  - 10 zdań trudnych w obu częściach: negacja (3), ironia (2), ocena pośrednia (3), pochwała + krytyka (2).
- **Zasady oznaczania:**
  - Fakt bez oceny oznaczam jako neutralny.
  - W opinii mieszanej decyduje ocena głównego przedmiotu wypowiedzi, a przy równorzędnych ocenach człon po „ale”.
  - W części ogólnej oceniam wydźwięk z perspektywy autora. W części finansowej oceniam, czy informacja jest korzystna dla opisywanej spółki.
- **Ujednolicenie etykiet:** modele mają różną kolejność klas (Voicelab `{0: negative, …}`, bardsai `{0: positive, …}`). Dlatego mapuję etykiety jawnie po nazwach, a nieznana etykieta zatrzymuje obliczenia:

```python
MAPA = {'positive': 'pozytywny', 'neutral': 'neutralny', 'negative': 'negatywny'}
def ujednolic(label):
    if label.lower() not in MAPA:
        raise ValueError(f'Nieznana etykieta: {label}')
    return MAPA[label.lower()]
```

## LINK DO GITGUBA https://github.com/damianero47/Klasyfikacja-tekstu-i-analiza-sentymentu
## 3. Wyniki

**Cały zbiór (n = 30)**

| Model | Trafienia | Accuracy | Macro-F1 |
|---|---|---|---|
| Voicelab (baseline) | 21/30 | 0,700 | 0,705 |
| bardsai finance | 19/30 | 0,633 | 0,603 |
| zero-shot mDeBERTa | 17/30 | 0,567 | 0,560 |

**Metryki dla klas (precision / recall / F1)**

| Klasa | Voicelab | Finance |
|---|---|---|
| pozytywny | 0,70 / 0,70 / 0,70 | 0,75 / 0,60 / 0,67 |
| neutralny | 0,58 / 0,70 / 0,64 | 0,56 / 1,00 / 0,71 |
| negatywny | 0,88 / 0,70 / 0,78 | 0,75 / 0,30 / 0,43 |

**Macierze pomyłek** (wiersze: etykieta ręczna, kolumny: predykcja)
<img width="2250" height="690" alt="lab09_macierze" src="https://github.com/user-attachments/assets/95dc690e-203c-4d29-b5e5-699d3c26bca0" />



**Części zbioru (n = 15)**

| Część | Voicelab: trafienia / acc / macro-F1 | Finance: trafienia / acc / macro-F1 |
|---|---|---|
| ogólna | 11/15 / 0,733 / 0,711 | 10/15 / 0,667 / 0,630 |
| finansowa | 10/15 / 0,667 / 0,655 | 9/15 / 0,600 / 0,571 |

Na zdaniach trudnych Voicelab trafił 7/10, a model finansowy 3/10.

## 4. Analiza i interpretacja

W nawiasach podaję pewność modelu (score).

| Zdanie | Ręczna | Voicelab | Finance | Możliwa przyczyna |
|---|---|---|---|---|
| Wyniki nie były tak słabe, jak obawiali się analitycy. | poz | poz | **neg** (1,00) | **Negacja:** model finansowy reaguje na słowo „słabe”. |
| Zysk wyniósł zaledwie 2 mln zł wobec 40 mln zł rok wcześniej. | neg | neg | **poz** (0,89) | **Ocena pośrednia:** „zysk” przeważa nad „zaledwie” i spadkiem. |
| Koszty obsługi długu spadły mimo wzrostu stóp procentowych. | poz | **neu** (0,80) | poz | **Perspektywa spółki:** tu wiedza domenowa pomogła. |
| Świetny kwartał: dopiero trzecia z rzędu strata i kolejne zwolnienia. | neg | **poz** (0,91) | **neu** | **Ironia:** żaden model jej nie rozpoznał. |
| Świetnie, znowu odwołali mój pociąg. | neg | neg (0,40) | **neu** (1,00) | **Ironia poza domeną:** model finansowy uznaje ją za neutralną. |

- **Model finansowy poza domeną** oznacza oceny niefinansowe jako neutralne: 4 z 5 negatywnych zdań ogólnych, z pewnością 1,00. Stąd recall klasy neutralnej 1,00, a negatywnej tylko 0,30.
- **Model finansowy w domenie** trafnie ocenia fakty ważne dla spółki, np. spadek kosztów długu i obniżenie ratingu. Myli się jednak na negacji, ironii i ocenie pośredniej (1/5 trudnych zdań finansowych), co sugeruje, że opiera się na słowach-kluczach.
- **Voicelab** lepiej radzi sobie z konstrukcjami językowymi, ale myli klasy neutralną i pozytywną. Na przykład zdanie „Biblioteka jest otwarta od poniedziałku do soboty.” oznaczył jako pozytywne.
- **Zero-shot** najsłabiej rozpoznaje klasę neutralną (recall 0,40). Przykłady rozbieżności z klasyfikatorami:
  - „Świetnie, znowu odwołali mój pociąg.” zero-shot ocenił jako **pozytywne** (0,95);
  - „Na jutro zapowiadają przelotne opady deszczu.” ocenił jako **negatywne** (0,99), czyli przeniósł wiedzę o świecie na zdanie bez oceny.
- **Ograniczenia:**
  - W części liczącej 15 zdań jedno zdanie to około 6,7 pkt proc. accuracy, więc różnice między modelami w częściach (po jednym zdaniu) nie są rozstrzygające.
  - Zbiór oznaczała jedna osoba, a zdania trudne są nadreprezentowane.

## 5. Wnioski

- **Specjalizacja nie pomogła na tym zbiorze.** W części finansowej model domenowy trafił 9/15 zdań, a Voicelab 10/15. Na całym zbiorze macro-F1 wyniosło 0,603 wobec 0,705.
- **Model domenowy wnosi wiedzę o znaczeniu informacji dla spółki**, ale słabiej radzi sobie z negacją, ironią i oceną pośrednią. Poza domeną przesuwa predykcje w stronę klasy neutralnej.
- **Zero-shot ma najsłabszy wynik** (macro-F1 0,560), choć nie wymaga dostrajania.
- **Kierunki poprawy:** większy zbiór prawdziwych wiadomości finansowych oznaczony przez dwie osoby, przedziały ufności (bootstrap) i dostrojenie modelu na przykładach z negacją i ironią.

---

