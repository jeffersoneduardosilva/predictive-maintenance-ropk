# Dados

As cinco bases são públicas e pertencem a terceiros, por isso não são redistribuídas. Baixe cada uma da origem e
coloque nas pastas abaixo, que o git ignora. Para usar outro local, defina a variável de ambiente `ROPK_DADOS`.

| Base | Origem | Pasta | Arquivos usados |
|---|---|---|---|
| CWRU | [Case Western Reserve University](https://engineering.case.edu/bearingdatacenter) ([cópia no Kaggle](https://www.kaggle.com/datasets/astrollama/cwru-case-western-reserve-university-dataset), com os nomes usados aqui) | `dados/cwru/raw/cwru/` | 40 (0,13 GB) |
| Ottawa (UOEMD-VAFCVS) | [Mendeley Data msxs4vj48g](https://data.mendeley.com/datasets/msxs4vj48g) | `dados/ottawa/raw/` | 40 (0,82 GB) |
| MAFAULDA | [SMT/COPPE/UFRJ](http://www02.smt.ufrj.br/~offshore/mfs/page_01.html) ([cópia no Kaggle](https://www.kaggle.com/datasets/josh101/machinery-fault-database-induction-motor-fault)) | `dados/mafaulda/raw/` | 209 (3,6 GB) |
| Mendeley | [Mendeley Data zx8pfhdtnb, v. 2](https://data.mendeley.com/datasets/zx8pfhdtnb/2) | `dados/mendeley/raw/` | 20 (1,9 GB) |
| Paderborn | [KAt-DataCenter](https://mb.uni-paderborn.de/kat/forschung/kat-datacenter) ([cópia no Kaggle](https://www.kaggle.com/datasets/dippatel03/paderborn-db)) | `dados/paderborn/raw/` | 108 (0,94 GB) |

## Estrutura esperada

```
dados/
├── cwru/raw/cwru/
│   ├── Normal_0.mat ... Normal_3.mat                 saudável, 4 cargas
│   ├── IR007_0.mat ... IR021_3.mat                   pista interna
│   ├── OR0076_0.mat ... OR0216_3.mat                 pista externa
│   └── B007_0.mat ... B021_3.mat                     esfera
├── ottawa/raw/2_CSV_Data_Files/
│   ├── 1_Unloaded_Condition/
│   └── 2_Loaded_Condition/                           H_H, R_U, R_M, B_R e K_A, velocidades 1 a 4
├── mafaulda/raw/
│   ├── normal/
│   ├── imbalance/
│   ├── horizontal-misalignment/
│   └── vertical-misalignment/                        as demais pastas não são usadas
├── mendeley/raw/
│   └── Test 01_*.zip ... Test 20_*.zip               não descompactar
└── paderborn/raw/
    └── K001/ ... KA04/ ... KI04/ ...                 uma pasta por rolamento
```

Na MAFAULDA, os programas escolhem até 80 arquivos por classe em amostragem uniforme da lista ordenada. A escolha só
se repete se as quatro pastas estiverem completas.

## Conferir os arquivos

[`SHA256SUMS`](SHA256SUMS) traz a soma de cada arquivo que os programas leem. Para conferir se o dado baixado é o
mesmo:

```bash
cd dados
sha256sum --quiet -c SHA256SUMS
```

## Coleta piloto do ROPK

Os dados da coleta de 14/11/2026 não existem em outro lugar e, por isso, estão neste repositório, em
[`coleta_piloto/dados/`](../coleta_piloto/dados).

## Referências das bases

- **CWRU:** Case Western Reserve University, *Bearing Data Center*.
- **Ottawa:** Sehri, M.; Dumond, P. *University of Ottawa constant and variable speed electric motor vibration and
  acoustic fault signature dataset*. Data in Brief, v. 53, 110144, 2024. DOI 10.1016/j.dib.2024.110144.
- **MAFAULDA:** SMT/COPPE/UFRJ, *Machinery Fault Database*.
- **Mendeley:** Brito, L. et al. *Mechanical faults in rotating machinery dataset (normal, unbalance, misalignment,
  looseness)*. Mendeley Data, v. 2, 2023. DOI 10.17632/zx8pfhdtnb.2.
- **Paderborn:** Lessmeier, C. et al. *Condition monitoring of bearing damage in electromechanical drive systems by
  using motor current signals of electric motors: a benchmark data set for data-driven classification*. European
  Conference of the PHM Society, 2016.
