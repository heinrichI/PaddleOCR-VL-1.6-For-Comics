# Исследование: стабилизация loss при SFT VLM моделей

## Проблема

Loss скачет от 0.7 до 13+ на соседних шагах при SFT дообучении PaddleOCR-VL-1.6.
grad_norm до 800+. Dataset: 344 изображения комиксов с OCR ground truth.

## Корневые причины

### 1. Малый effective batch size

batch_size=1 с gradient_accumulation_steps=8 даёт effective batch=8.
Один "тяжёлый" сэмпл (длинный текст, большое изображение) может дать
градиент на порядок больше, чем обычный.

### 2. Динамическое разрешение ViT

В PaddleOCR-VL/Qwen2-VL количество визуальных токенов на изображение
варьируется от 66 до几千. Это катастрофическая дисперсия магнитуды
градиентов между семплами.

### 3. HF Trainer: reduction='mean' vs 'sum'

Trainer усредняет loss по микро-батчам (reduction='mean'), а не считает
общий loss по всем токенам. Исправлено в transformers v4.45+ (PR #34191).
Наша версия 4.55.0 уже содержит исправление.

### 4. Несовпадение длины последовательностей

При padding=True разные сэмплы имеют разную длину response.
Паддинг-токены маскируются (-100), но ratio prompt/response
варьируется, влияя на loss.

## Рекомендации по гиперпараметрам

| Параметр | Было | Рекомендация | Причина |
|----------|------|-------------|---------|
| learning_rate | 1e-6 | **5e-6** | Слишком низкий для 344 сэмплов |
| warmup_steps | 10 | **10-15% от total steps** | 10 шагов — недостаточно |
| gradient_accumulation | 8 | **16-32** | Увеличить effective batch |
| max_grad_norm | 1.0 | 1.0 | Уже оптимально |
| label_smoothing | 0.1 | 0.05-0.1 | Уже на месте |
| save_steps | 200 | 100 | Чаще сохранять для выбора лучшего |

## Техники стабилизации

### Gradient accumulation

Увеличение effective batch size с 8 до 16-32 снижает дисперсию
оценки градиента. Каждый шаг логирования будет ближе к реальному
направлению оптимизации.

### Data filtering

Удалить или oversample сэмплы с аномально длинным текстом (>500 символов).
Эти сэмплы дают экстремальные loss значения.

### Gradient checkpointing

Включить `gradient_checkpointing=True` для экономии памяти.
Позволяет увеличить batch size или sequence length.

### Curriculum learning

Начинать с коротких последовательностей, постепенно увеличивая
максимальную длину. Снижает начальную нестабильность.

## Анализ из открытых проектов

### Qwen2-VL (3-stage training)

1. **Stage 1**: Обучение ViT на image-text парах
2. **Stage 2**: Разморозка всех параметров
3. **Stage 3**: Фиксация ViT, дообучение только LLM

Источник: https://arxiv.org/abs/2409.12191

### LLaVA-1.5

- Обучает весь LLM, не только адаптер
- Использует learning rate 2e-5 с warmup ratio 0.03
- Effective batch size 128

### PaddlePaddle official config

- learning_rate: 5e-6
- warmup_steps: 10
- gradient_accumulation: 8
- packing: True (упаковка нескольких сэмплов в один sequence)

## Текущие настройки проекта

```python
learning_rate = 1e-6        # Слишком низкий
warmup_steps = 10           # Слишком мало
gradient_accumulation = 8   # Увеличить до 16
max_grad_norm = 1.0         # Оптимально
label_smoothing = 0.1       # Оптимально
batch_size = 1              # Ограничение GPU
num_epochs = 6
```

## План действий

1. Увеличить `gradient_accumulation_steps` до 16
2. Увеличить `learning_rate` до 5e-6
3. Увеличить `warmup_steps` до 30-50
4. Включить `gradient_checkpointing=True`
5. Мониторить средний loss за эпоху, а не за шаг
