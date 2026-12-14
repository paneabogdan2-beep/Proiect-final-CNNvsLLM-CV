# Proiect-final-CNNvsLLM-CV
# CNNvsGemini — Comparație ResNet50 (Fine-Tuning) vs. Gemini pe Benchmark de 15 Clase de Animale

Acest proiect explorează și compară performanța unui model convoluțional antrenat prin *fine-tuning* (`ResNet50`) cu un model multimodal de ultimă generație (`Gemini`, implicit `gemini-3.5-flash-lite`) pe un benchmark de clasificare a imaginilor cu **15 clase de animale sălbatice**, incluzând atât evaluarea comparativă, cât și un **demo interactiv autonom** în Google Colab / Jupyter.

---

## Caracteristici principale

- **Comparație directă pe 15 clase:** evaluează predicțiile modelului `ResNet50 (Fine-Tuning)` (probabilități `softmax` și `top-3` clase) alături de răspunsurile structurate `JSON` returnate de `Gemini`.
- **Gestionarea animalelor în afara celor 15 clase (*out-of-distribution*):** `Gemini` identifică cea mai apropiată clasă din cele 15 (`closest_class`) împreună cu un procent estimat de siguranță (`0–100%`), iar atunci când animalul din imagine nu aparține listei de 15 clase, raportează și animalul real identificat (`detected_animal`) alături de procentul său estimat de siguranță.
- **Execuție autonomă a demo-ului interactiv:** celula de demo rulează de sine stătător (inclusiv după resetarea accidentală a runtime-ului sau după inactivitate prelungită), montând `Google Drive` la nevoie, încărcând checkpoint-ul din `ARTIFACTS_DIR` și deducând clasele din checkpoint sau din artefactele salvate.
- **Interfață interactivă în două coloane:**
  - **Stânga:** istoric vizual cu carduri de comparație pentru fiecare imagine încărcată, timpi de inferență și buton **Șterge** pe fiecare card pentru eliminarea individuală a comparațiilor.
  - **Dreapta:** panou de metrici actualizat în timp real (`încredere medie`, `acordul ResNet50 ↔ Gemini` și `latența medie`), recalculat automat la adăugarea sau ștergerea unei comparații.
  - **Flux rapid și fără scroll blocant:** butonul **Încarcă imagine** rămâne direct disponibil după fiecare rulare, iar stilul `CSS` injectat la final elimină scrollbar-ul vertical al zonei de output din Colab.

---

## Structura proiectului

```text
CNNvsGemini/
├── artifacts/
│   ├── resnet50_fine_tuning_best.pth   # Checkpoint-ul modelului ResNet50 fine-tuned
│   ├── gemini_eval_meta.json           # Metadate și lista claselor (opțional, pentru deducere)
│   └── gemini_eval_results.csv         # Rezultate evaluare anterioară (opțional, pentru deducere)
└── README.md
```

---

## Cerințe și configurare

### Dependențe Python
- `torch`, `torchvision`
- `Pillow`
- `google-genai`
- `ipywidgets`
- `ipython`
- `pandas` *(opțional, folosit doar la deducerea claselor din `gemini_eval_results.csv`)*

### Configurare în Google Colab
1. **Checkpoint `ResNet50`:** plasează fișierul `resnet50_fine_tuning_best.pth` în `/content/drive/MyDrive/CNNvsGemini/artifacts/`. Dacă runtime-ul a fost resetat și Drive nu este montat, demo-ul va încerca montarea automată la nevoie.
2. **Cheie API `Gemini` (opțională):** adaugă `GEMINI_API_KEY` în **Colab Secrets** (`userdata`) sau ca variabilă de mediu (`os.environ["GEMINI_API_KEY"]`). Dacă cheia lipsește, interfața pornește fără erori blocante și permite testarea cu `ResNet50`.

---

## Utilizare

1. Rulează celula demo-ului interactiv în notebook.
2. Verifică mesajul `[DEMO READY]` pentru confirmarea dispozitivului (`cuda` / `cpu`), a numărului de clase și a disponibilității clientului `Gemini`.
3. Apasă **Încarcă imagine** pentru a testa o fotografie:
   - Cardul nou apare în lista din stânga cu predicțiile `ResNet50` (`top-3`) și `Gemini`.
   - Dacă animalul nu se află în cele 15 clase, cardul evidențiază animalul real identificat și procentul său estimat.
   - Panoul **Metrici Sesiune Demo** din dreapta se actualizează automat.
4. Folosește butonul **Șterge** de pe orice card pentru a elimina o comparație nedorită și a recalcula metricile sesiunii.

---

## Note tehnice

- **Procentele de siguranță:** pentru `ResNet50`, valorile reprezintă probabilități obținute prin `softmax`. Pentru `Gemini`, procentele (`0–100%`) sunt estimări auto-raportate cerute prin prompt (`JSON`), utile pentru comparație calitativă și analiză de caz, nu probabilități calibrate statistic.
- **Portabilitate după resetarea sesiunii:** rularea din nou a celulei autonome reface starea modelului și a interfeței fără a necesita reexecutarea întregului pipeline anterior.
