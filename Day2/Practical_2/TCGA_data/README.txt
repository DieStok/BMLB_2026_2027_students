TCGA LUAD + LUSC data for the Day2 practical (fetched 2026-08-04 by the course agent).

Sources (all public research data):
  1. Clinical + expression: cBioPortal PanCanAtlas 2018 studies (TCGA-CDR derived,
     Liu et al. 2018, Cell 173:400-416, doi:10.1016/j.cell.2018.02.052)
     - https://github.com/cBioPortal/datahub/tree/master/public/luad_tcga_pan_can_atlas_2018
     - https://github.com/cBioPortal/datahub/tree/master/public/lusc_tcga_pan_can_atlas_2018
       (data_clinical_patient.txt, data_clinical_sample.txt, data_timeline_treatment.txt,
        data_mrna_seq_v2_rsem.txt, 20512 genes, RSEM)
  2. GDC API clinical (raw drug names) - https://api.gdc.cancer.gov/cases (TCGA-LUAD + TCGA-LUSC)

Files:
  TCGA_LUAD_LUSC_clinical.tsv                  merged patient+sample clinical (FULL)
  TCGA_LUAD_LUSC_drugs.tsv                     long-format drugs/treatments
  TCGA_LUAD_LUSC_expression_log2rsem.npz       FULL samples x genes, log2(RSEM+1), float32
  (generated separately) TCGA_LUAD_LUSC_umap_pca.npz    seeded PCA/UMAP first-10 dims
  (generated separately) TCGA_LUAD_LUSC_ydata_report.html  ydata-profiling report

Ethics note: TCGA is public data; patient barcodes are technically identifying. The
practical asks students to treat them as sensitive and not attempt re-identification.
