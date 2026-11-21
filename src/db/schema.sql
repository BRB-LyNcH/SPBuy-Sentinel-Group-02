-- SP-buy fraud detection: RDS MySQL schema (PBI: create tables for the cleaned data)
-- Run once as the master user (MySQL Workbench or: mysql -h <host> -u <user> -p < rds/schema.sql)

CREATE DATABASE IF NOT EXISTS ca1 CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
-- separate database for MLflow metadata (see mlflow-eb/); keeps app data and tracking data apart
CREATE DATABASE IF NOT EXISTS mlflow CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci;
USE ca1;

-- NOTE: only keys, country_code, customer_id and is_fraud are NOT NULL. src/cleaning.py turns invalid
-- values (negatives, unparsable dates/booleans) into NaN on purpose, so those columns accept NULL.

-- customers: one row per customer ---------------------------------------------------------
CREATE TABLE IF NOT EXISTS customers (
    customer_id                      VARCHAR(16)  NOT NULL,
    country_code                     CHAR(2)      NOT NULL,
    mobile_verified                  TINYINT(1) NULL,
    num_orders_last_50days           INT NULL,
    num_cancelled_orders_last_50days INT NULL,
    num_refund_orders_last_50days    INT NULL,
    total_payment_last_50days        DOUBLE NULL,
    num_associated_customers         INT NULL,
    first_order_datetime             DATETIME     NULL,      -- genuinely missing for some customers
    batch_tag                        VARCHAR(32)  NOT NULL,  -- which ETL batch last wrote this row
    PRIMARY KEY (customer_id),
    KEY idx_customers_country (country_code)
) ENGINE=InnoDB;

-- orders: one row per order. order_id is only unique WITHIN a country (EDA finding) -------
CREATE TABLE IF NOT EXISTS orders (
    country_code       CHAR(2)      NOT NULL,
    order_id           VARCHAR(16)  NOT NULL,
    collect_type       VARCHAR(16) NULL,
    payment_method     VARCHAR(32)  NOT NULL,
    order_value        DOUBLE NULL,
    num_items_ordered  INT NULL,
    refund_value       DOUBLE NULL,
    order_date         DATE NULL,
    batch_tag          VARCHAR(32)  NOT NULL,
    PRIMARY KEY (country_code, order_id),
    KEY idx_orders_date (order_date),
    KEY idx_orders_payment (payment_method)
) ENGINE=InnoDB;

-- labels: fraud label per order + the link order -> customer (orders has no customer_id) ---
CREATE TABLE IF NOT EXISTS labels (
    country_code  CHAR(2)      NOT NULL,
    order_id      VARCHAR(16)  NOT NULL,
    customer_id   VARCHAR(16)  NOT NULL,
    is_fraud      TINYINT(1)   NOT NULL,
    batch_tag     VARCHAR(32)  NOT NULL,
    PRIMARY KEY (country_code, order_id),
    KEY idx_labels_customer (customer_id),
    KEY idx_labels_fraud (is_fraud)
) ENGINE=InnoDB;

-- ETL audit trail: one row per load -----------------------------------------------------------
CREATE TABLE IF NOT EXISTS etl_batches (
    id              INT AUTO_INCREMENT PRIMARY KEY,
    batch_tag       VARCHAR(32) NOT NULL,
    loaded_at       TIMESTAMP   NOT NULL DEFAULT CURRENT_TIMESTAMP,
    customers_rows  INT NOT NULL,
    orders_rows     INT NOT NULL,
    labels_rows     INT NOT NULL,
    KEY idx_batch (batch_tag)
) ENGINE=InnoDB;

-- NOTE on foreign keys: labels -> orders and labels -> customers are NOT enforced.
-- The cleaned base data has ~443 labels with no matching order and 14 labels whose customer
-- has no profile (EDA issue log). Enforced FKs would reject those rows and could fail an
-- unseen demo batch. The relationships are expressed through the keys/indexes above and
-- through the views below instead.

-- Views ------------------------------------------------------------------------------------
CREATE OR REPLACE VIEW v_labelled_orders AS            -- what the model table is built from
SELECT l.country_code, l.order_id, l.customer_id, l.is_fraud,
       o.collect_type, o.payment_method, o.order_value, o.num_items_ordered,
       o.refund_value, o.order_date
FROM labels l
JOIN orders o ON o.country_code = l.country_code AND o.order_id = l.order_id;

CREATE OR REPLACE VIEW v_model_table AS                -- + customer profile (LEFT: 14 have none)
SELECT lo.*, c.mobile_verified, c.num_orders_last_50days, c.num_cancelled_orders_last_50days,
       c.num_refund_orders_last_50days, c.total_payment_last_50days,
       c.num_associated_customers, c.first_order_datetime
FROM v_labelled_orders lo
LEFT JOIN customers c ON c.customer_id = lo.customer_id;
