# HiFi-GAN · HW3

Tacotron2 + HiFi-GAN V1 для синтеза английской речи, моно 22 050 Гц. [Отчёт (PDF)](report_final.pdf) · [Модели](https://huggingface.co/YaItco/hifigan-ljspeech) · [Полные логи обучения](https://huggingface.co/YaItco/hifigan-ljspeech/tree/main/logs)

Откройте [Demo.ipynb в Colab](https://colab.research.google.com/github/YaItco/HiFi-GAN/blob/main/Demo.ipynb), выберите GPU и нажмите **Run all**. Датасет и текст задаются в секции 3. Для приватного репозитория загрузите [ноутбук](Demo.ipynb) в Colab и разрешите ему читать секрет `GITHUB_TOKEN` с доступом к репозиторию.

## Локальный запуск

Из корня репозитория, Linux x86-64, Python 3.13, компилятор C/C++. Для первой загрузки моделей нужен интернет.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_resources.py --model robust --logs
```

По умолчанию используется `robust`. Для другой модели укажите `--model baseline` или `--model control` при загрузке и `checkpoint_path=pretrained_models/<модель>/generator.pth` при синтезе.

```bash
python synthesize.py 'text="Hello from HiFi-GAN."' output_dir=outputs/text
DATASET=$(python scripts/download_dataset.py)
python synthesize.py "datasets.root=$DATASET" output_dir=outputs/dataset
python scripts/evaluate_tts.py --audio-dir outputs/dataset --output-dir outputs/metrics
```

Загрузчик использует внешний датасет курса. Для своего ZIP передайте `--url` с публичной ссылкой Яндекс Диска. В архиве ожидается `transcriptions/<id>.txt`. Результаты — WAV по ID, `utmos.csv` и `utmos_summary.csv`.

## Обучение

Распакуйте [LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/) в `data/LJSpeech-1.1/` (`metadata.csv` и `wavs/`). Нужен CUDA GPU с BF16. Команды сохраняют логи Comet локально.

```bash
python train.py -cn hifigan_final writer.mode=offline
python scripts/prepare_predicted_mels.py
python scripts/prepare_val_tts.py
python train.py -cn hifigan_control writer.mode=offline
python train.py -cn hifigan_robust writer.mode=offline
```

Baseline обучается 200 эпох на GT mel. Из его полного чекпойнта Control и Robustness обучаются ещё по 50 эпох на GT и teacher-forced mel соответственно.

Чтобы оценить Baseline на GT mel тестовой выборки LJSpeech, выполните

```bash
python inference.py -cn hifigan_test inferencer.from_pretrained=saved/hifigan-v1-final/checkpoint-final.pth writer.mode=offline
```
