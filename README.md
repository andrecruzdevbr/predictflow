# PredictFlow

### Transforme dados em decisões que aumentam seu faturamento

O **PredictFlow** é um SaaS de previsão de demanda pensado para pequenos negócios que precisam decidir melhor — com linguagem simples, visual moderno e foco em resultado.

![Preview do Dashboard](docs/assets/dashboard_preview.png)

> Adicione um print do dashboard em `docs/assets/dashboard_preview.png` para destacar seu portfólio no LinkedIn e GitHub.

---

## Qual problema ele resolve?

Muitos negócios operam no escuro: não sabem quando a demanda vai subir, quando vai cair e quanto isso impacta o faturamento.

O PredictFlow ajuda você a:
- antecipar movimento dos próximos dias,
- agir antes de perder vendas,
- priorizar ações com maior retorno.

---

## Funcionalidades principais

- Login com WhatsApp (simulado)
- Cadastro simples de conta (simulado)
- Suporte a múltiplos segmentos:
  - Barbearia
  - Academia
  - Clínica
  - Dentista
  - Imobiliária
- Quatro indicadores visuais:
  - Demanda prevista
  - Crescimento
  - Risco
  - Faturamento estimado
- Dois gráficos claros:
  - Histórico
  - Previsão (10 dias)
- Recomendações automáticas por segmento
- Alertas inteligentes:
  - Risco de queda
  - Crescimento esperado
  - Oportunidade de faturamento
- Exportação para Excel

---

## Por que este projeto é diferente?

- Interface com cara de produto real (dark mode premium)
- Linguagem de negócio (sem jargão técnico no frontend)
- Estrutura organizada e fácil de evoluir
- Pronto para demos comerciais e validação de startup

---

## Tecnologias utilizadas

- Python
- Streamlit
- Plotly
- Pandas
- NumPy
- FastAPI (base de backend disponível no projeto)

---

## Estrutura do projeto

```text
predictflow/
├── app/
│   └── dashboard.py
├── api/
│   └── main.py
├── data/
│   ├── demanda_multisegmento.csv
│   └── segments/
│       ├── barbearia.csv
│       ├── academia.csv
│       ├── clinica.csv
│       ├── dentista.csv
│       └── imobiliaria.csv
├── models/
├── src/
├── requirements.txt
└── README.md
```

---

## Como rodar o projeto

### 1) Criar ambiente virtual

```bash
python -m venv .venv
```

### 2) Ativar ambiente

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 3) Instalar dependências

```bash
pip install -r requirements.txt
```

### 4) Executar dashboard

```bash
streamlit run app/dashboard.py
```

- Login demo: informe WhatsApp e use o código **1234**.

---

## Estratégia de monetização (MVP)

- Teste gratuito
- Plano mensal: **R$ 59,90**
- Sem contrato

---

## Para recrutadores e clientes

Este projeto demonstra:
- visão de produto,
- foco em experiência do usuário,
- leitura de dados aplicada a negócio,
- capacidade de entregar algo vendável e apresentável.

---

## Licença

Uso para estudo, portfólio e demonstrações. Ajuste termos conforme sua estratégia comercial.
