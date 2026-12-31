<p align="center">
  <img src="images/banner.jpg" alt="thenandtensor: films drawn entirely with Python" width="100%">
</p>

<h3 align="center">Coding × Python Digital Art × AI</h3>

<p align="center">
  <b>Came here from Instagram? Welcome. This is the code behind the videos.</b><br>
  No camera and no editing app. Every drop, petal, spark and note of music is drawn by Python.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-ff9a3c?style=flat-square&logo=python&logoColor=white">
  <img alt="100% code" src="https://img.shields.io/badge/made%20with-100%25%20code-e0326e?style=flat-square">
  <img alt="Vertical Full HD" src="https://img.shields.io/badge/film-1080%20%C3%97%201920-7a2ad0?style=flat-square">
</p>

---

## 🔥 Film 1: One Drop

A drop falls. The splash freezes into a crown, the crown catches fire and folds into a rose, and the rose blows away as sparks and ash. It is the same 175,000 points all the way, and every one of them is a tiny letter or symbol.

<table>
  <tr>
    <td width="33%"><img src="one-drop/images/1-water.webp" alt="A drop falls and its splash becomes a crown of water" width="100%"></td>
    <td width="33%"><img src="one-drop/images/2-fire.webp" alt="The crown catches fire and folds into a rose" width="100%"></td>
    <td width="33%"><img src="one-drop/images/3-ash.webp" alt="The rose blows away as sparks and ash" width="100%"></td>
  </tr>
  <tr>
    <td align="center">Water</td>
    <td align="center">Fire</td>
    <td align="center">Ash</td>
  </tr>
</table>

<p align="center">
  <a href="https://cdn.jsdelivr.net/gh/coderSky10/thenandtensor-insta@main/one-drop/watch.mp4"><b>▶ Watch the film with music</b></a>
  &nbsp;·&nbsp;
  <a href="one-drop/one-drop-full-hd.mp4?raw=true"><b>⬇ Full HD film</b></a>
  &nbsp;·&nbsp;
  <a href="one-drop/one_drop.py"><b>📄 Get the code</b></a>
</p>

**Make your own in your browser:** [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/coderSky10/thenandtensor-insta/blob/main/one-drop/one_drop_colab.ipynb)

<details>
<summary><b>Change the words and sparks</b></summary>
<br>

| Add this | What it does |
|---|---|
| `--line1 "Happy birthday,"` | Changes the first big line at the end |
| `--line2 "Mum."` | Changes the second big line |
| `--line3 "..."` | Changes the small line |
| `--clean` | Leaves out all the writing |
| `--seed 7` | Gives different sparks, stars and ash |
| `--width 2160` | Makes the film in 4K |

</details>

<details>
<summary><b>How does it work?</b></summary>
<br>

- **The code on screen is the real code.** The formulas that scroll under the picture are the ones that shape the crown and the rose.
- **One long ribbon** of points winds eight times around the middle. One formula lifts it into a splash, another folds it into petals, and the film slides from the first to the second.
- **The colours** follow the fire formula. Each point turns from blue to gold to red when the fire reaches it.
- **The wind** comes from the right. Half the points fly off as sparks, and half settle on the water as ash.
- **The music** is built from sine waves too.

</details>

---

## How to run it

**In your browser (easiest):** press the "Open in Colab" button under the film. You need a free Google account. Then press ▶ on each box, from top to bottom.

**On your own computer:**

1. Press the green **Code** button at the top of this page, choose **Download ZIP**, and unzip it.
2. Install [Python](https://www.python.org/downloads/) 3.10 or newer.
3. Open a terminal in the unzipped folder and run:

```bash
pip install -r requirements.txt

cd one-drop
python one_drop.py --still 11               # one picture, to check it works
python one_drop.py --width 540              # a small, faster film
python one_drop.py                          # Full HD with music
```

On a small two-core computer, Full HD took about 6 minutes.

---

<p align="center">
  More films are on the way: Python art, ASCII art and point clouds.<br>
  <b>⭐ Star this page to find it again, and tag <i>thenandtensor</i> on Instagram if you make one.</b>
</p>
