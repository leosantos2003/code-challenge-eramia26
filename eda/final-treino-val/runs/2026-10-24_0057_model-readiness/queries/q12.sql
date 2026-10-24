-- q12: Age (sociodemografico3) distribution by outcome, plus edge values
-- basis: full
SELECT CASE WHEN DESFECHO = 1 THEN 'died (1)' ELSE 'recovered (0)' END AS outcome, count(*) AS n, quantile_cont(sociodemografico3, 0.1) AS p10, quantile_cont(sociodemografico3, 0.25) AS p25, median(sociodemografico3) AS p50, quantile_cont(sociodemografico3, 0.75) AS p75, quantile_cont(sociodemografico3, 0.9) AS p90, count(*) FILTER (sociodemografico3 = 0) AS age_zero, count(*) FILTER (sociodemografico3 > 100) AS age_over_100 FROM s1 GROUP BY DESFECHO ORDER BY DESFECHO;
