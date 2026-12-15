-- Vehicle Damage Assessment System
-- Schema for vehicle_db — matches indian_rc_dataset.csv (1000 rows)
--
-- HOW TO IMPORT YOUR REAL DATA (MySQL Workbench):
--   1. Run this file first to create the database and table:
--        Server → Data Import → Import from Self-Contained File → select this seed.sql → Start Import
--      OR in the MySQL CLI:
--        mysql -u root -p < "d:\HP\OneDrive\Desktop\MAJOR\backend\src\db\seed.sql"
--
--   2. Then import indian_rc_dataset.csv via MySQL Workbench Table Data Import Wizard:
--        a. Open MySQL Workbench → connect to your server
--        b. Expand vehicle_db → right-click the `vehicles` table → Table Data Import Wizard
--        c. Browse to: d:\HP\OneDrive\Desktop\MAJOR\RC Project\indian_rc_dataset.csv
--           (export your .xlsx to .csv first if needed — File → Save As → CSV UTF-8 in Excel)
--        d. Select "Use existing table" → vehicle_db.vehicles
--        e. Map columns (they match exactly) → click Next → Finish
--
--   3. Verify the import:
--        SELECT COUNT(*) FROM vehicles;   -- should return 1000

CREATE DATABASE IF NOT EXISTS rc_verification
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE rc_verification;

CREATE TABLE IF NOT EXISTS vehicles (
    id                INT            AUTO_INCREMENT PRIMARY KEY,
    vehicle_number    VARCHAR(15)    NOT NULL UNIQUE,
    chassis_number    VARCHAR(17)    NOT NULL UNIQUE,
    engine_number     VARCHAR(15)    NOT NULL,
    owner_name        VARCHAR(50)    NOT NULL,
    brand             VARCHAR(20)    NOT NULL,
    model             VARCHAR(20)    NOT NULL,
    color             VARCHAR(15)    NOT NULL,
    fuel_type         VARCHAR(10)    NOT NULL,
    vehicle_class     VARCHAR(10)    NOT NULL,
    registration_date DATE           NOT NULL,
    INDEX idx_vehicle_number (vehicle_number),
    INDEX idx_chassis_number (chassis_number)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;
