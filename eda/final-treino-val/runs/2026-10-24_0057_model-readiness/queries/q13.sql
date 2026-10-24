-- q13: Rare sociodemografico4 codes: how many codes and rows fall under 50 and under 20 rows (one-hot / target-encoding risk; 5-fold training folds see ~80% of these)
-- basis: full
WITH g AS (SELECT sociodemografico4, count(*) AS n FROM s1 GROUP BY sociodemografico4) SELECT count(*) AS codes_total, count(*) FILTER (n < 50) AS codes_under_50, sum(n) FILTER (n < 50) AS rows_under_50, count(*) FILTER (n < 20) AS codes_under_20, sum(n) FILTER (n < 20) AS rows_under_20, min(n) AS smallest_code_rows FROM g;
