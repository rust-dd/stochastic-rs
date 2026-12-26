//! Limit-order book (`Side`, `Order`, `Trade`, `OrderBook`) with price-time matching and cancels.
//!
//! $$
//! \text{mid}_t=\frac{best\\_bid_t+best\\_ask_t}{2},\quad \Delta q_t=\text{arrivals}-\text{cancellations}
//! $$
//!
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::time::SystemTime;
use std::time::UNIX_EPOCH;

use ordered_float::OrderedFloat;

/// Size below which a maker order counts as filled and leaves the book, so the rounding residue of
/// partial fills (`1e-17`, say) cannot leave a maker stuck in the queue.
const EPSILON: f64 = 1e-9;

/// A total‑ordered price key (wraps `f64` so it can live in a `BTreeMap`).
pub type Price = OrderedFloat<f64>;

/// Order side; also the direction of an Almgren–Chriss parent order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
  /// Bids for the requested quantity.
  Buy,
  /// Offers the requested quantity for sale.
  Sell,
}

/// A single limit order resting in the order book.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Order {
  /// Unique order identifier.
  pub id: u64,
  /// Order side (buy/sell).
  pub side: Side,
  /// Order/trade price.
  pub price: f64,
  /// Order/trade size.
  pub size: f64,
  /// Arrival time in microseconds since the Unix epoch.
  pub timestamp: u128,
}

impl Order {
  /// The timestamp records arrival. Orders at a given price fill in insertion order.
  pub const fn new(id: u64, side: Side, price: f64, size: f64, timestamp: u128) -> Self {
    Self {
      id,
      side,
      price,
      size,
      timestamp,
    }
  }
}

/// Executed trade (taker × maker).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Trade {
  /// Aggressing side of the trade.
  pub taker_side: Side,
  /// Order/trade price.
  pub price: f64,
  /// Order/trade size.
  pub size: f64,
  /// Taker order identifier.
  pub taker_id: u64,
  /// Maker order identifier.
  pub maker_id: u64,
}

/// One price level: the price and the total size resting at it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct Level {
  /// Limit or execution price per unit of the asset.
  pub price: f64,
  /// Total quantity still resting at this price across all orders.
  pub size: f64,
}

impl Level {
  /// The size is aggregated across orders at this price.
  pub const fn new(price: f64, size: f64) -> Self {
    Self { price, size }
  }
}

/// What a limit order did on arrival: its id and the trades it crossed into.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Placement {
  /// Identifier assigned to the incoming order.
  pub order_id: u64,
  /// Fills against resting orders, in matching order.
  pub trades: Vec<Trade>,
}

/// What a market order did: its id, its trades and the size the book could not fill.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Execution {
  /// Identifier assigned to the incoming order.
  pub order_id: u64,
  /// Fills against resting orders, in matching order.
  pub trades: Vec<Trade>,
  /// Remaining quantity after matching against resting liquidity.
  pub unfilled: f64,
}

/// Both sides of the book, each from its best price outwards.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Depth {
  /// Resting buy orders by price level.
  pub bids: Vec<Level>,
  /// Resting sell orders by price level.
  pub asks: Vec<Level>,
}

fn level((&price, queue): (&Price, &VecDeque<Order>)) -> Level {
  Level {
    price: price.into_inner(),
    size: queue.iter().map(|o| o.size).sum(),
  }
}

/// Limit orders matched by price and then by time within a price level.
#[derive(Debug, Clone, Default)]
pub struct OrderBook {
  bids: BTreeMap<Price, VecDeque<Order>>, // best bid = last key
  asks: BTreeMap<Price, VecDeque<Order>>, // best ask = first key
  index: HashMap<u64, (Side, Price)>,     // id → (side, price) for O(1) cancel
  next_id: u64,
}

impl OrderBook {
  /// New empty book.
  pub fn new() -> Self {
    Self::default()
  }

  #[cfg(feature = "python")]
  pub(crate) fn snapshot(&self) -> (u64, impl Iterator<Item = &Order>) {
    (
      self.next_id,
      self.bids.values().chain(self.asks.values()).flatten(),
    )
  }

  #[cfg(feature = "python")]
  pub(crate) fn from_snapshot(next_id: u64, orders: Vec<Order>) -> Option<Self> {
    let mut book = Self {
      next_id,
      ..Self::default()
    };
    for order in orders {
      if order.id == 0
        || order.id > next_id
        || !order.price.is_finite()
        || !order.size.is_finite()
        || order.size <= 0.0
      {
        return None;
      }
      let price = Price::from(order.price);
      if book.index.insert(order.id, (order.side, price)).is_some() {
        return None;
      }
      let levels = match order.side {
        Side::Buy => &mut book.bids,
        Side::Sell => &mut book.asks,
      };
      levels.entry(price).or_default().push_back(order);
    }
    if let (Some(bid), Some(ask)) = (book.best_bid(), book.best_ask())
      && bid.price >= ask.price
    {
      return None;
    }
    Some(book)
  }

  /// A market order consuming liquidity until `size` fills or the contra side runs out; it never
  /// rests in the book.
  pub fn execute_order(&mut self, side: Side, mut size: f64) -> Execution {
    assert!(size > 0.0, "size must be positive");
    self.next_id += 1;
    let taker_id = self.next_id;
    let mut trades = Vec::new();

    match side {
      Side::Buy => {
        let mut empty_prices = Vec::new();
        let price_keys: Vec<Price> = self.asks.keys().copied().collect();
        for ask_price in price_keys {
          if size == 0.0 {
            break;
          }
          if let Some(queue) = self.asks.get_mut(&ask_price) {
            while size > 0.0 {
              if let Some(maker) = queue.front_mut() {
                let traded = size.min(maker.size);
                size -= traded;
                maker.size -= traded;
                trades.push(Trade {
                  taker_side: Side::Buy,
                  price: maker.price,
                  size: traded,
                  taker_id,
                  maker_id: maker.id,
                });
                if maker.size <= EPSILON {
                  let maker_id = maker.id;
                  queue.pop_front();
                  self.index.remove(&maker_id);
                }
              } else {
                break;
              }
            }
            if queue.is_empty() {
              empty_prices.push(ask_price);
            }
          }
        }
        for p in empty_prices {
          self.asks.remove(&p);
        }
      }
      Side::Sell => {
        let mut empty_prices = Vec::new();
        let price_keys: Vec<Price> = self.bids.keys().copied().collect();
        for bid_price in price_keys.into_iter().rev() {
          // high → low
          if size == 0.0 {
            break;
          }
          if let Some(queue) = self.bids.get_mut(&bid_price) {
            while size > 0.0 {
              if let Some(maker) = queue.front_mut() {
                let traded = size.min(maker.size);
                size -= traded;
                maker.size -= traded;
                trades.push(Trade {
                  taker_side: Side::Sell,
                  price: maker.price,
                  size: traded,
                  taker_id,
                  maker_id: maker.id,
                });
                if maker.size <= EPSILON {
                  let maker_id = maker.id;
                  queue.pop_front();
                  self.index.remove(&maker_id);
                }
              } else {
                break;
              }
            }
            if queue.is_empty() {
              empty_prices.push(bid_price);
            }
          }
        }
        for p in empty_prices {
          self.bids.remove(&p);
        }
      }
    }

    Execution {
      order_id: taker_id,
      trades,
      unfilled: size,
    }
  }

  /// Add limit order.
  pub fn add_order(&mut self, side: Side, price: f64, mut size: f64) -> Placement {
    assert!(size > 0.0, "size must be positive");
    self.next_id += 1;
    let taker_id = self.next_id;
    let timestamp = SystemTime::now()
      .duration_since(UNIX_EPOCH)
      .unwrap_or(std::time::Duration::ZERO)
      .as_micros();
    let mut trades = Vec::<Trade>::new();

    match side {
      Side::Buy => {
        let mut empty_prices = Vec::new();
        let cross_prices: Vec<Price> = self
          .asks
          .range_mut(..=Price::from(price))
          .map(|(&p, _)| p)
          .collect();
        for ask_price in cross_prices {
          if size == 0.0 {
            break;
          }
          if let Some(queue) = self.asks.get_mut(&ask_price) {
            while size > 0.0 {
              if let Some(maker) = queue.front_mut() {
                let traded = size.min(maker.size);
                size -= traded;
                maker.size -= traded;
                trades.push(Trade {
                  taker_side: Side::Buy,
                  price: maker.price,
                  size: traded,
                  taker_id,
                  maker_id: maker.id,
                });
                if maker.size <= EPSILON {
                  // remove maker order → also drop from index
                  let maker_id = maker.id;
                  queue.pop_front();
                  self.index.remove(&maker_id);
                }
              } else {
                break;
              }
            }
            if queue.is_empty() {
              empty_prices.push(ask_price);
            }
          }
        }
        for p in empty_prices {
          self.asks.remove(&p);
        }
        if size > 0.0 {
          let order = Order {
            id: taker_id,
            side,
            price,
            size,
            timestamp,
          };
          self
            .bids
            .entry(Price::from(price))
            .or_default()
            .push_back(order);
          self.index.insert(taker_id, (side, Price::from(price)));
        }
      }
      Side::Sell => {
        let mut empty_prices = Vec::new();
        let cross_prices: Vec<Price> = self
          .bids
          .range_mut(Price::from(price)..)
          .map(|(&p, _)| p)
          .collect();
        for bid_price in cross_prices.into_iter().rev() {
          // high → low
          if size == 0.0 {
            break;
          }
          if let Some(queue) = self.bids.get_mut(&bid_price) {
            while size > 0.0 {
              if let Some(maker) = queue.front_mut() {
                let traded = size.min(maker.size);
                size -= traded;
                maker.size -= traded;
                trades.push(Trade {
                  taker_side: Side::Sell,
                  price: maker.price,
                  size: traded,
                  taker_id,
                  maker_id: maker.id,
                });
                if maker.size <= EPSILON {
                  let maker_id = maker.id;
                  queue.pop_front();
                  self.index.remove(&maker_id);
                }
              } else {
                break;
              }
            }
            if queue.is_empty() {
              empty_prices.push(bid_price);
            }
          }
        }
        for p in empty_prices {
          self.bids.remove(&p);
        }
        if size > 0.0 {
          let order = Order {
            id: taker_id,
            side,
            price,
            size,
            timestamp,
          };
          self
            .asks
            .entry(Price::from(price))
            .or_default()
            .push_back(order);
          self.index.insert(taker_id, (side, Price::from(price)));
        }
      }
    }
    Placement {
      order_id: taker_id,
      trades,
    }
  }

  /// Cancel an existing order by id.
  pub fn cancel_order(&mut self, id: u64) -> bool {
    let Some((side, price)) = self.index.remove(&id) else {
      return false;
    };
    let book = match side {
      Side::Buy => &mut self.bids,
      Side::Sell => &mut self.asks,
    };
    if let Some(queue) = book.get_mut(&price) {
      if let Some(pos) = queue.iter().position(|o| o.id == id) {
        queue.remove(pos);
      }
      if queue.is_empty() {
        book.remove(&price);
      }
    }
    true
  }

  /// Highest price among resting buy orders, if any.
  pub fn best_bid(&self) -> Option<Level> {
    self.bids.iter().next_back().map(level)
  }

  /// Lowest price among resting sell orders, if any.
  pub fn best_ask(&self) -> Option<Level> {
    self.asks.iter().next().map(level)
  }

  /// Mid-price (average of best bid and best ask). `None` if either side is empty.
  pub fn mid(&self) -> Option<f64> {
    Some((self.best_bid()?.price + self.best_ask()?.price) / 2.0)
  }

  /// Bid-ask spread (best ask − best bid). `None` if either side is empty.
  pub fn spread(&self) -> Option<f64> {
    Some(self.best_ask()?.price - self.best_bid()?.price)
  }

  /// Resting liquidity grouped by price on both sides of the book.
  pub fn depth(&self) -> Depth {
    Depth {
      bids: self.bids.iter().rev().map(level).collect(),
      asks: self.asks.iter().map(level).collect(),
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn add_and_cancel() {
    let mut ob = OrderBook::new();
    let id1 = ob.add_order(Side::Buy, 10.0, 5.0).order_id;
    ob.add_order(Side::Buy, 10.0, 3.0);
    assert_eq!(ob.best_bid().unwrap().size, 8.0);
    assert!(ob.cancel_order(id1));
    assert_eq!(ob.best_bid().unwrap().size, 3.0);
    assert!(!ob.cancel_order(999));
  }

  #[test]
  fn match_flow() {
    let mut ob = OrderBook::new();
    ob.add_order(Side::Buy, 100.0, 5.0);
    let trades = ob.add_order(Side::Sell, 99.0, 3.0).trades;
    assert_eq!(trades.len(), 1);
    assert_eq!(trades[0].size, 3.0);
    assert_eq!(ob.best_bid().unwrap().size, 2.0);
  }

  #[test]
  fn execute_market_order() {
    let mut ob = OrderBook::new();
    ob.add_order(Side::Sell, 101.0, 4.0); // best ask
    ob.add_order(Side::Sell, 102.0, 2.0);
    let filled = ob.execute_order(Side::Buy, 5.0);
    assert_eq!(filled.trades.len(), 2);
    assert_eq!(filled.unfilled, 0.0);
    // Book now has 1 @ 102 ask remaining
    assert_eq!(ob.best_ask().unwrap().size, 1.0);
  }
}
