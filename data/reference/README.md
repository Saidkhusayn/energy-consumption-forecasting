# Public Reference Data

This folder contains small, reviewed datasets that are safe and useful to keep in Git.

## Uzbekistan Public Holidays

`uzbekistan_public_holidays_2022_2025.csv` contains the nine statutory
non-working holiday dates for each year from 2022 through 2025. The extra 2025
coverage supports the first next-day forecast after the historical dataset. The
seven fixed dates come from Uzbekistan government guidance. The two religious
dates come from year-specific presidential decisions because their Gregorian
dates change annually.

Official sources:

- [Statutory non-working holidays](https://gov.uz/oz/advice/728/document/3753)
- [Ramadan Hayit 2022](https://president.uz/oz/lists/view/5165), [2023](https://president.uz/oz/lists/view/6173), and [2024](https://president.uz/oz/lists/view/7150)
- [Qurbon Hayit 2022](https://president.uz/oz/lists/view/5304), [2023](https://president.uz/uz/lists/view/6438), and [2024](https://gov.uz/oz/religions/news/view/13619)
- [Ramadan Hayit 2025](https://president.uz/oz/lists/view/7976)
- [Qurbon Hayit 2025](https://www.president.uz/oz/lists/view/8178)

The table records the statutory holiday date only. It does not label transferred weekends or additional non-working days declared around a holiday. The holiday-centered analysis separately examines the three days before and after each listed date.

Defender of the Fatherland Day on January 14 is not included because it is not a statutory non-working day. Add other celebrations only as a separately named analysis group so they are not confused with public holidays.

When extending the date range, add one row per holiday occurrence, use an official source for variable religious dates, retain the source URL in each row, and check for duplicate dates.
