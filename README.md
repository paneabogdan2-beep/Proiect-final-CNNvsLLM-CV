# CNNvsGemini — Comparație ResNet50 (Fine-Tuning) vs. Gemini pe Benchmark de 15 Clase de Animale

Acest proiect compară performanța unui model convoluțional antrenat prin *fine-tuning* (`ResNet50`) cu un model multimodal (`Gemini`, implicit `gemini-3.5-flash-lite`) pe un benchmark de clasificare a imaginilor cu **15 clase de animale sălbatice**, incluzând atât evaluarea pe split-ul `80% / 10% / 10%`, cât și un **demo interactiv autonom** în Google Colab / Jupyter.

Repozitoriul conține **doar notebook-ul (`.ipynb`) și acest `README.md`** — nu include setul de date, fișierele de split pre-generate sau checkpoint-urile antrenate. Cine descarcă notebook-ul **pornește de la 0**: descarcă datele, generează split-ul, antrenează `ResNet50`, rulează evaluarea comparativă și folosește demo-ul interactiv.

---

## Ce trebuie să faci ca să rulezi totul de la 0

### 1. Pregătește mediul de lucru (Google Colab sau local)
- **În Google Colab (recomandat):** deschide notebook-ul în Colab, activează un GPU din meniul **Runtime → Change runtime type** (de ex. `T4 GPU` sau superior) și montează `Google Drive` când ți se solicită, astfel încât dataset-ul, split-ul și checkpoint-urile să se păstreze între sesiuni.
- **Local:** folosește un mediu Python (`venv` / `conda`) cu GPU CUDA (dacă este disponibil) și instalează pachetele necesare înainte de a rula celulele:
  ```bash
  pip install torch torchvision Pillow google-genai ipywidgets ipython pandas scikit-learn matplotlib
  ```

### 2. Descarcă și organizează setul de date (15 clase)
Deoarece imaginile nu sunt incluse în repozitoriu, descarcă de pe sursa ta aleasă un set de imagini organizat pe **15 clase de animale sălbatice** (câte un subdirector pentru fiecare clasă) și plasează-l într-un folder accesibil din notebook (de ex. pe `Google Drive` sau pe discul local).

Structura așteptată a folderului brut de imagini:
```text
dataset_15_clase/
├── clasa_01/
│   ├── img_001.jpg
│   └── ...
├── clasa_02/
│   └── ...
└── ... (total 15 foldere/clase)
```

Verifică înainte de rulare:
- fiecare dintre cele **15 clase** are suficiente imagini curate și valide (fără fișiere corupte sau formate neacceptate);
- numele folderelor de clasă sunt clare și consistente (acestea vor defini etichetele și ordinea claselor în notebook).

### 3. Configurează cheia API pentru `Gemini`
- **În Google Colab:** deschide **Secrets** (pictograma cu cheie din bara laterală stângă), adaugă o cheie nouă numită exact `GEMINI_API_KEY` și activează accesul pentru notebook.
- **Local / variabilă de mediu:** setează `GEMINI_API_KEY` în mediul sistemului (`export GEMINI_API_KEY="cheia_ta"` pe Linux/macOS sau `$env:GEMINI_API_KEY="cheia_ta"` în PowerShell).
- **Fără cheie API:** poți rula în continuare pregătirea datelor, antrenarea/evaluarea `ResNet50` și demo-ul în modul local cu `ResNet50`, însă apelurile către `Gemini` nu vor putea fi executate până nu adaugi cheia.

### 4. Setează căile în secțiunea de configurare a notebook-ului
La începutul notebook-ului, actualizează căile din secțiunea de configurare astfel încât să indice:
- folderul cu **setul de date brut (15 clase)** descărcat de tine;
- folderul de lucru / artefacte (`ARTIFACTS_DIR`) unde notebook-ul va salva automat manifestul de split (`80% / 10% / 10%`), checkpoint-ul `ResNet50` (`resnet50_fine_tuning_best.pth`) și fișierele de rezultate/metadate.

### 5. Rulează notebook-ul în ordine (de la 0)
Parcurge celulele secvențial pentru a parcurge întregul flux:
1. **Încărcare și verificare date:** verifică cele 15 clase, numără imaginile și curăță/filtrează eventualele fișiere invalide.
2. **Generare split (`80% train / 10% val / 10% test`):** creează împărțirea pe seturi (cu seed fix) și salvează manifestul de split în folderul de artefacte pentru reproducibilitate.
3. **Antrenare `ResNet50` (Feature Extraction + Fine-Tuning):** antrenează modelul pe `train`, monitorizează performanța pe `val` și salvează cel mai bun checkpoint (`resnet50_fine_tuning_best.pth`).
4. **Evaluare `ResNet50` pe `test`:** calculează metricile pe setul de test (`Accuracy`, `Macro-F1`, timp de inferență etc.) și salvează rezultatele.
5. **Evaluare `Gemini` pe `test`:** rulează evaluarea pe același set de test folosind `gemini-3.5-flash-lite` (cu răspuns structurat `JSON` pe lista celor 15 clase + gestionarea cazurilor *out-of-distribution*) și salvează rezultatele/metadatele.
6. **Comparație și demo interactiv:** compară rezultatele `ResNet50 vs. Gemini` și pornește celula de demo interactiv.

---

## Funcționalități incluse în notebook și demo

- **Comparație directă pe 15 clase:** evaluează predicțiile modelului `ResNet50 (Fine-Tuning)` (probabilități `softmax` și `top-3` clase) alături de răspunsurile structurate `JSON` returnate de `Gemini`.
- **Gestionarea animalelor în afara celor 15 clase (*out-of-distribution*):** `Gemini` identifică cea mai apropiată clasă din cele 15 (`closest_class`) împreună cu un procent estimat de siguranță (`0–100%`), iar atunci când animalul din imagine nu aparține listei de 15 clase, raportează și animalul real identificat (`detected_animal`) alături de procentul său estimat de siguranță.
- **Execuție autonomă a demo-ului interactiv:** după ce ai antrenat și salvat checkpoint-ul, celula de demo poate rula și de sine stătător (inclusiv după resetarea runtime-ului sau inactivitate), montând `Google Drive` la nevoie, încărcând checkpoint-ul din `ARTIFACTS_DIR` și deducând clasele din checkpoint sau din artefactele salvate.
- **Interfață interactivă în două coloane:**
  - **Stânga:** istoric vizual cu carduri de comparație pentru fiecare imagine încărcată, timpi de inferență și buton **Șterge** pe fiecare card pentru eliminarea individuală a comparațiilor.
  - **Dreapta:** panou de metrici actualizat în timp real (`încredere medie`, `acordul ResNet50 ↔ Gemini` și `latența medie`), recalculat automat la adăugarea sau ștergerea unei comparații.
  - **Flux rapid și fără scroll blocant:** butonul **Încarcă imagine** rămâne direct disponibil după fiecare rulare, iar stilul `CSS` injectat la final elimină scrollbar-ul vertical al zonei de output din Colab.

---

## Note tehnice și bune practici

- **Procentele de siguranță:** pentru `ResNet50`, valorile reprezintă probabilități obținute prin `softmax`. Pentru `Gemini`, procentele (`0–100%`) sunt estimări auto-raportate cerute prin prompt (`JSON`), utile pentru comparație calitativă și analiză de caz, nu probabilități calibrate statistic.
- **Timp și resurse:** antrenarea `ResNet50` și evaluarea pe setul de test durează mult mai puțin pe GPU decât pe CPU; dacă rulezi pe un set mare de imagini, salvează periodic artefactele pe `Google Drive` pentru a nu pierde progresul la o eventuală deconectare a sesiunii.
- **Verificarea numelui modelului `Gemini`:** dacă apar erori de tip `model not found` la rularea evaluării sau a demo-ului, verifică în celulele notebook-ului ca identificatorul modelului (implicit `gemini-3.5-flash-lite`) să corespundă exact unui model disponibil pe contul/proiectul tău cu SDK-ul `google-genai`.

