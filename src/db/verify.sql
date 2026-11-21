USE ca1;
-- 1. row counts (compare with the CSVs: customers 901,312 / orders 949,889 / labels 950,318)
SELECT 'customers' t, COUNT(*) n FROM customers UNION ALL
SELECT 'orders', COUNT(*) FROM orders UNION ALL
SELECT 'labels', COUNT(*) FROM labels;
-- 2. relationship checks (expected: 444 labels w/o order, 14 distinct customers
--    missing (15 label rows), 15 orders w/o label)
SELECT COUNT(*) AS labels_without_order FROM labels l
  LEFT JOIN orders o USING (country_code, order_id) WHERE o.order_id IS NULL;
SELECT COUNT(DISTINCT l.customer_id) AS customers_missing,
       COUNT(*) AS labels_without_customer
  FROM labels l LEFT JOIN customers c USING (customer_id) WHERE c.customer_id IS NULL;
SELECT COUNT(*) AS orders_without_label FROM orders o
  LEFT JOIN labels l USING (country_code, order_id) WHERE l.order_id IS NULL;
-- 3. fraud rate (expect ~11%)
SELECT COUNT(*) AS n, SUM(is_fraud) AS frauds, ROUND(100*AVG(is_fraud),2) AS fraud_pct FROM labels;
-- 4. the view the model table is built from
SELECT COUNT(*) AS model_rows FROM v_model_table;
-- 5. audit trail
SELECT * FROM etl_batches ORDER BY id DESC LIMIT 5;
