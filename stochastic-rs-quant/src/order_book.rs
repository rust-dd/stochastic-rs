//! Limit-order book (`Side`, `Order`, `Trade`, `OrderBook`) with price-time matching and cancels.
//!
//! $$
//! \text{mid}_t=\frac{best\\_bid_t+best\\_ask_t}{2},\quad \Delta q_t=\text{arrivals}-\text{cancellations}
//! $$
//!
use std::collections::BTreeMap;
use std::collections::HashMap;
use std::collections::VecDeque;
use std::collections::hash_map::Entry;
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
  index: HashMap<u64, (Side, Price)>,     // id → price level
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

  #[cfg(any(feature = "python", test))]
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
      let queue = levels.entry(price).or_default();
      // Binary search must respect the snapshot's FIFO order within each price level.
      if queue.back().is_some_and(|last| last.id >= order.id) {
        return None;
      }
      queue.push_back(order);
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
  pub fn execute_order(&mut self, side: Side, size: f64) -> Execution {
    self.match_order(side, size, None)
  }

  /// Cross at the resting prices, then queue any residual at the limit price.
  pub fn add_order(&mut self, side: Side, price: f64, size: f64) -> Placement {
    let key = Price::from(price);
    let Execution {
      order_id,
      trades,
      unfilled,
    } = self.match_order(side, size, Some(key));
    if unfilled > 0.0 {
      let book = match side {
        Side::Buy => &mut self.bids,
        Side::Sell => &mut self.asks,
      };
      book.entry(key).or_default().push_back(Order {
        id: order_id,
        side,
        price,
        size: unfilled,
        timestamp: SystemTime::now()
          .duration_since(UNIX_EPOCH)
          .unwrap_or(std::time::Duration::ZERO)
          .as_micros(),
      });
      self.index.insert(order_id, (side, key));
    }
    Placement { order_id, trades }
  }

  fn match_order(&mut self, side: Side, mut size: f64, limit: Option<Price>) -> Execution {
    assert!(size > 0.0, "size must be positive");
    self.next_id += 1;
    let taker_id = self.next_id;
    let mut trades = Vec::new();

    while size > 0.0 {
      let best = match side {
        Side::Buy => self.asks.first_entry(),
        Side::Sell => self.bids.last_entry(),
      };
      let Some(mut level) = best else {
        break;
      };
      if limit.is_some_and(|price| match side {
        Side::Buy => *level.key() > price,
        Side::Sell => *level.key() < price,
      }) {
        break;
      }
      let queue = level.get_mut();
      while size > 0.0 {
        let Some(maker) = queue.front_mut() else {
          break;
        };
        let traded = size.min(maker.size);
        size -= traded;
        maker.size -= traded;
        trades.push(Trade {
          taker_side: side,
          price: maker.price,
          size: traded,
          taker_id,
          maker_id: maker.id,
        });
        if maker.size <= EPSILON {
          self.index.remove(&maker.id);
          queue.pop_front();
        }
      }
      if queue.is_empty() {
        level.remove();
      }
    }

    Execution {
      order_id: taker_id,
      trades,
      unfilled: size,
    }
  }

  /// Cancel an existing order by id.
  pub fn cancel_order(&mut self, id: u64) -> bool {
    let Entry::Occupied(entry) = self.index.entry(id) else {
      return false;
    };
    let &(side, price) = entry.get();
    let book = match side {
      Side::Buy => &mut self.bids,
      Side::Sell => &mut self.asks,
    };
    let Some(queue) = book.get_mut(&price) else {
      return false;
    };
    if queue.front().is_some_and(|o| o.id == id) {
      queue.pop_front();
    } else if queue.back().is_some_and(|o| o.id == id) {
      queue.pop_back();
    } else if let Ok(pos) = queue.binary_search_by_key(&id, |o| o.id) {
      queue.remove(pos);
    } else {
      return false;
    }
    entry.remove();
    if queue.is_empty() {
      book.remove(&price);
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

  fn check_index(book: &OrderBook) {
    let mut count = 0;
    for (side, levels) in [(Side::Buy, &book.bids), (Side::Sell, &book.asks)] {
      for (&price, queue) in levels {
        assert!(!queue.is_empty());
        for maker in queue {
          assert_eq!(book.index.get(&maker.id), Some(&(side, price)));
          assert!(maker.size > 0.0);
          count += 1;
        }
      }
    }
    assert_eq!(count, book.index.len());
  }

  #[test]
  fn restored_price_levels_keep_increasing_ids_and_cancel_before_a_sweep() {
    let ask = |id, price| Order::new(id, Side::Sell, price, 1.0, 0);
    let invalid = [1, 3, 2, 4].map(|id| ask(id, 100.0));
    assert!(OrderBook::from_snapshot(4, invalid.into()).is_none());

    let orders = vec![ask(2, 100.0), ask(1, 101.0), ask(3, 100.0), ask(4, 100.0)];
    let mut book = OrderBook::from_snapshot(4, orders).unwrap();
    assert!(book.cancel_order(3));
    assert!(!book.cancel_order(3));
    check_index(&book);
    let sweep = book.execute_order(Side::Buy, 4.0);
    assert_eq!(sweep.unfilled, 1.0);
    assert!(sweep.trades.iter().map(|t| t.maker_id).eq([2, 4, 1]));
    check_index(&book);
  }

  #[test]
  fn cancellation_only_removes_the_index_entry_if_the_order_was_found() {
    let mut book = OrderBook::new();
    book.add_order(Side::Buy, 100.0, 1.0);
    for price in [100.0, 99.0] {
      book.index.insert(2, (Side::Buy, Price::from(price)));
      assert!(!book.cancel_order(2));
      assert!(book.index.contains_key(&2));
    }
  }

  #[test]
  fn fills_follow_price_then_fifo_and_respect_the_limit_on_both_sides() {
    for (maker, taker, step) in [(Side::Sell, Side::Buy, 1.0), (Side::Buy, Side::Sell, -1.0)] {
      let mut book = OrderBook::new();
      let far = book.add_order(maker, 100.0 + 2.0 * step, 6.0).order_id;
      let first = book.add_order(maker, 100.0, 2.0).order_id;
      let second = book.add_order(maker, 100.0, 3.0).order_id;
      let next = book.add_order(maker, 100.0 + step, 4.0).order_id;
      let fills = book.execute_order(taker, 2.5);
      assert_eq!(fills.trades[0].maker_id, first);
      assert_eq!(fills.trades[1].maker_id, second);
      assert_eq!(fills.trades[1].size, 0.5);
      assert!(!book.cancel_order(first));
      check_index(&book);
      let crossing = book.add_order(taker, 100.0 + step, 7.0);
      assert_eq!(crossing.trades.len(), 2);
      assert_eq!(crossing.trades[0].maker_id, second);
      assert_eq!(crossing.trades[0].size, 2.5);
      assert_eq!(crossing.trades[1].maker_id, next);
      assert_eq!(crossing.trades[1].price, 100.0 + step);
      check_index(&book);
      assert!(book.cancel_order(crossing.order_id));
      let sweep = book.execute_order(taker, 7.0);
      assert_eq!(sweep.trades.len(), 1);
      assert_eq!(sweep.trades[0].maker_id, far);
      assert_eq!(sweep.unfilled, 1.0);
      check_index(&book);
      assert!(book.index.is_empty());
    }
  }

  #[test]
  fn cancellation_preserves_fifo_after_partial_fills_and_wrapped_queues() {
    let mut book = OrderBook::new();
    for _ in 0..64 {
      book.add_order(Side::Buy, 3.0, 1.0);
    }
    book.execute_order(Side::Sell, 47.5);
    for _ in 0..47 {
      book.add_order(Side::Buy, 3.0, 1.0);
    }
    for id in [48, 112, 80, 63, 66, 94] {
      assert!(book.cancel_order(id));
      assert!(!book.cancel_order(id));
      check_index(&book);
    }
    let ids = (49..112)
      .filter(|i| ![63, 65, 66, 80, 94].contains(i))
      .collect::<Vec<_>>();
    let sweep = book.execute_order(Side::Sell, ids.len() as f64 - EPSILON * 0.5);
    assert_eq!(
      sweep.trades.iter().map(|t| t.maker_id).collect::<Vec<_>>(),
      ids
    );
    assert!(book.index.is_empty());
    check_index(&book);
  }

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
