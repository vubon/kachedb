use std::thread;
use std::time::Duration;

use kachedb_core::SlabPool;
use kachedb_hash::ShardedSwissTable;
use kachedb_net::Connection;
use kachedb_net::durability::{AofDispatch, AppendFsync, Checkpoint, WriterRequest, set_dispatch};

#[test]
fn pipeline_checks_expiry_after_waiting_for_aof() {
    let checkpoint = Checkpoint {
        generation: [0; 16],
        sequence: 0,
    };
    let (dispatch, requests) = AofDispatch::new(checkpoint, AppendFsync::Always);
    set_dispatch(dispatch);
    let mut conn = Connection::new();
    let table = ShardedSwissTable::new();
    let mut pool = SlabPool::new(0, 4 * 1024 * 1024).unwrap();
    let pipeline = b"*5\r\n$3\r\nSET\r\n$3\r\nkey\r\n$1\r\nx\r\n$2\r\nPX\r\n$1\r\n1\r\n*2\r\n$4\r\nPTTL\r\n$3\r\nkey\r\n";

    thread::scope(|scope| {
        let writer = scope.spawn(move || {
            for _ in 0..2 {
                let request = requests.recv_timeout(Duration::from_secs(5)).unwrap();
                let WriterRequest::Record {
                    done: Some(done), ..
                } = request
                else {
                    panic!("expected synchronous AOF record");
                };
                // Hold the SET acknowledgement beyond its TTL before the
                // connection can evaluate the following PTTL.
                thread::sleep(Duration::from_millis(20));
                done.send(()).unwrap();
            }
        });
        conn.read_from(&mut &pipeline[..]).unwrap();
        conn.process_incoming(&table, &mut pool).unwrap();
        let mut actual = Vec::new();
        conn.flush_to_stream(&mut actual).unwrap();

        conn.set_current_sec(100);
        conn.read_from(&mut &pipeline[..]).unwrap();
        conn.process_incoming(&table, &mut pool).unwrap();
        writer.join().unwrap();

        assert_eq!(actual, b"+OK\r\n:-2\r\n");
        actual.clear();
        conn.flush_to_stream(&mut actual).unwrap();
        assert_eq!(actual, b"+OK\r\n:1\r\n");
    });
}
