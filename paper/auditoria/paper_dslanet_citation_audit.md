# Reporte de Auditoría de Citas en LaTeX

- **Manuscrito**: `C:\Users\gusta\OneDrive - Universidad Tecnológica de Panamá\Tesis\DSLAnet-1.2\paper\paper_dslanet.tex`
- **LaTeX Resaltado**: `C:\Users\gusta\OneDrive - Universidad Tecnológica de Panamá\Tesis\DSLAnet-1.2\paper\auditoria\paper_dslanet_audited.tex`
- **PDF Compilado**: `C:\Users\gusta\OneDrive - Universidad Tecnológica de Panamá\Tesis\DSLAnet-1.2\paper\auditoria\paper_dslanet_audited.pdf`
- **Fecha**: `2026-11-24T09:55:23.535310+00:00`

---

## 1. Resumen del Semáforo

| Estado | Cantidad | Significado |
| :--- | :---: | :--- |
| 🟢 **VERDE** | **42** | Afirmación respaldada con alta fidelidad por el texto citado |
| 🟡 **AMARILLO** | **0** | Respaldo parcial, paráfrasis amplia o posible cita secundaria |
| 🔴 **ROJO** | **0** | Afirmación fáctica sin cita, clave inexistente o contradicción |
| 🔵 **AZUL** | **0** | Cita comodín (`\cite{?: ...}`) resuelta contra biblioteca Zotero |
| ⚪ **OMITIDO (Nivel 0)** | **125** | Prosa estructural o metodológica propia (0 tokens) |
| **Total Auditables** | **42** | Total de oraciones verificadas contra fuentes |

## 2. Eficiencia de la Cascada de 4 Niveles (Ahorro de Tokens)

- **Oraciones totales en el `.tex`**: `167`
- **Podadas en Nivel 0/1 (prosa propia/transiciones)**: `125`
- **Recuperadas de Caché SQLite (0 ms / 0 tokens)**: `0`
- **Resueltas en Nivel 2 con Cross-Encoder NLI Local (0 tokens LLM)**: `42`
- **Enviadas a Nivel 3 (Micro-Batching Gemini)**: `0` en `0` llamada(s)
- **Tokens reales consumidos en Gemini**: `0` (`in=0`, `out=0`)
- **Tokens estimados ahorrados vs. RAG clásico**: `~2,605,200`

---

## 5. Cobertura y Balance Bibliográfico (Zotero vs. Manuscrito)

- **Fuentes cargadas en biblioteca**: `45` (`45` con texto `.md`/`.pdf`)
- **Fuentes únicas citadas en `.tex`**: `45`
