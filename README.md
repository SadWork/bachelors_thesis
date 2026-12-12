# Компиляция статической маршрутизации с нелинейностью до агрегации

Автор — [SadWork](https://github.com/SadWork).

В скрытом слое каждый нейрон усредняет отклики BiReLU по обученному статическому распределению маршрутов. Компилятор сохраняет наиболее вероятные маршруты и массы остальных входов по группам. Общие префиксные статистики позволяют вычислять вклад каждой группы при индивидуальном пороге нейрона.

На CIFAR-10 скомпилированный классификатор при обработке одного изображения на Apple M3 Pro работал в 2,81 раза быстрее точного кеша той же сети и требовал в 10,3 раза меньше памяти для массивов и явных рабочих буферов. Средняя потеря тестовой точности по трём запускам составила 0,35 п.п. на CIFAR-10, 0,14 п.п. на Fashion-MNIST и 0,27 п.п. на CIFAR-100. Оптимизированный Dense FP32 показал меньшую задержку на том же процессоре.

| Материал | Файлы |
|---|---|
| Статья | [PDF](article/article.pdf), [LaTeX](article/article.tex), [библиография](article/references.bib) |
| Article in English | [PDF](article/article-en.pdf), [LaTeX](article/article-en.tex) |
| Обзор литературы | [42 работы и связь с экспериментом](linkreview.md) |
| Доклады | [O-slide](o-slide.pdf), [M-talk](m-talk.pdf), [текст выступлений](speaker-notes.md) |
| Итоговый доклад | [Final-talk](final-talk.pdf), [слайды в SVG](final-talk-svg/), [текст выступления](final-talk-notes.md) |
| Вычислительный эксперимент | [Код, протоколы и данные для воспроизведения](outputs/README.md) |

## Сборка PDF

Final-talk собирается из редактируемых SVG с помощью librsvg. Для статьи, O-slide и M-talk используются TeX Live, XeLaTeX, Biber, latexmk и шрифты CM Unicode.

```sh
(cd article && latexmk -xelatex -interaction=nonstopmode -halt-on-error article.tex article-en.tex)
latexmk -xelatex -interaction=nonstopmode -halt-on-error o-slide.tex m-talk.tex
rsvg-convert -f pdf -o final-talk.pdf final-talk-svg/*.svg
```
